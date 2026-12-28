import torch

torch.backends.cuda.matmul.allow_tf32 = True

import copy
import math
import warnings
from contextlib import nullcontext
from datetime import timedelta
from typing import List, Optional, Tuple, Union

from accelerate import Accelerator, DistributedType, InitProcessGroupKwargs
from accelerate.state import AcceleratorState
from tqdm import tqdm

from lmms_eval import utils
from lmms_eval.api.instance import Instance
from lmms_eval.api.model import lmms
from lmms_eval.api.registry import register_model

warnings.filterwarnings("ignore")

from loguru import logger as eval_logger

try:
    from llava.constants import DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX
    from llava.conversation import conv_templates
    from llava.mm_utils import (
        get_model_name_from_path,
        process_images,
        tokenizer_image_token,
    )
    from llava.model.builder import load_pretrained_model
except Exception as e:
    eval_logger.debug(
        "LLaVA is not installed. Please install LLaVA to use this model.\nError: %s" % e
    )

try:
    from visionzip.main import visionzip
    from visionzip.attention_reweight import (
        enable_text_attention_reweight_all_layers,
        text_attention_bias_context,
        reset_attention_vnv_stats,
    )
except Exception as e:
    eval_logger.debug(
        "VisionZip / attention_reweight is not available. Please check PYTHONPATH.\nError: %s" % e
    )


# Important for reproducibility with the old local script:
# use eager attention because we replace LLaMA self-attention forward manually.
best_fit_attn_implementation = "eager"


def _to_bool(x):
    if isinstance(x, bool):
        return x
    return str(x).strip().lower() in ["1", "true", "yes", "y"]


def _normalize_query_scope(scope: str) -> str:
    """
    attention_reweight.py expects:
      text_queries / all_queries / answer_queries

    Some old scripts used:
      answer

    We map answer -> answer_queries.
    """
    scope = str(scope).strip().lower()
    if scope == "answer":
        return "answer_queries"
    return scope


def _to_optional_float(x):
    if x is None:
        return None
    if isinstance(x, str):
        s = x.strip().lower()
        if s in {"", "none", "null", "nan"}:
            return None
    return float(x)


def _pop_first(kwargs, names, default=None):
    """Pop the first existing key from kwargs, otherwise return default."""
    for name in names:
        if name in kwargs:
            return kwargs.pop(name)
    return default


def _apply_until(text: str, until_list) -> str:
    """Apply lmms-eval stop strings after decoding."""
    if until_list is None:
        return text.strip()
    if isinstance(until_list, str):
        until_list = [until_list]
    for term in until_list:
        if term is None:
            continue
        term = str(term)
        if term and term in text:
            text = text.split(term)[0]
    return text.strip()


@register_model("llava_visionzip_reweight")
class LlavaVisionZipReweight(lmms):
    """
    LLaVA + VisionZip + attention reweight / final-layer visual-token drop for lmms-eval.

    Use the repository launchers, which add the artifact root, its LLaVA
    checkout, and lmms-eval checkout to PYTHONPATH automatically.

    Main fixes compared with the previous version:
      1. loglikelihood returns negative NLL, not positive loss;
      2. greedy-token check is shifted correctly for causal LM;
      3. generation output is truncated by lmms-eval stop strings;
      4. attention implementation defaults to eager;
      5. if reweight or final-layer visual dropping is enabled, batch_size is forced to 1 to avoid visual-span misalignment.
    """

    def __init__(
        self,
        pretrained: str = "liuhaotian/llava-v1.5-7b",
        truncation: Optional[bool] = True,
        device: Optional[str] = "cuda:0",
        batch_size: Optional[Union[int, str]] = 1,
        model_name=None,
        attn_implementation=best_fit_attn_implementation,
        device_map="cuda:0",
        conv_template="vicuna_v1",
        use_cache=True,
        tie_weights: bool = True,
        truncate_context=False,
        customized_config=None,
        **kwargs,
    ) -> None:
        super().__init__()

        # -------------------------
        # VisionZip arguments
        # -------------------------
        self.dominant = int(kwargs.pop("dominant", 108))
        self.contextual = int(kwargs.pop("contextual", 20))

        # -------------------------
        # Reweight arguments
        # -------------------------
        self.attn_text_reweight = _to_bool(kwargs.pop("attn_text_reweight", True))
        self.attn_use_count_aware_bias = _to_bool(
            kwargs.pop("attn_use_count_aware_bias", True)
        )
        self.attn_beta = float(kwargs.pop("attn_beta", 0.1))
        self.attn_reweight_layers = kwargs.pop("attn_reweight_layers", "11-28")

        # Layer-wise reweight profile.
        #   hard:     old behavior, selected layers use beta and other layers use 0.
        #   gaussian: gamma_l = beta * log(N0 / K) * exp(-(l - mean)^2 / (2 * variance)),
        #             normalized so max_l gamma_l = beta * log(N0 / K).
        self.attn_reweight_profile = str(
            kwargs.pop("attn_reweight_profile", "hard")
        ).strip().lower()

        # Allow both mean/mu and variance/var names for command-line convenience.
        mean_default = kwargs.pop("attn_reweight_mu", None)
        var_default = kwargs.pop("attn_reweight_var", None)
        sigma_default = kwargs.pop("attn_reweight_std", None)

        self.attn_reweight_mean = _to_optional_float(
            kwargs.pop("attn_reweight_mean", mean_default)
        )
        self.attn_reweight_variance = _to_optional_float(
            kwargs.pop("attn_reweight_variance", var_default)
        )
        self.attn_reweight_sigma = _to_optional_float(
            kwargs.pop("attn_reweight_sigma", sigma_default)
        )
        self.attn_reweight_min_weight = float(
            kwargs.pop("attn_reweight_min_weight", 0.0)
        )

        self.attn_key_scope = kwargs.pop("attn_key_scope", "prompt_text")
        self.attn_query_scope = _normalize_query_scope(
            kwargs.pop("attn_query_scope", "answer_queries")
        )
        self.attn_original_visual_tokens = int(
            kwargs.pop("attn_original_visual_tokens", 576)
        )
        self.attn_text_bias = float(kwargs.pop("attn_text_bias", 1.0))

        # Keep the same behavior as the old local script: K = dominant + contextual.
        # If you verify that your VisionZip implementation actually keeps a different
        # number of visual tokens, pass attn_num_visual_tokens explicitly.
        self.attn_num_visual_tokens = int(
            kwargs.pop("attn_num_visual_tokens", self.dominant + self.contextual)
        )

        # -------------------------
        # Final-layer visual-token dropping arguments
        # -------------------------
        # vdrop_final_layers=4 means: in the final 4 decoder layers, visual-token
        # key positions are masked before softmax. This can work together with
        # attention reweighting. Aliases are accepted for convenience.
        self.vdrop_final_layers = int(
            _pop_first(
                kwargs,
                [
                    "vdrop_final_layers",
                    "drop_final_visual_layers",
                    "drop_last_visual_layers",
                    "drop_final_v_layers",
                ],
                0,
            )
        )
        if self.vdrop_final_layers < 0:
            raise ValueError("vdrop_final_layers must be non-negative.")

        use_flash_attention_2 = kwargs.pop("use_flash_attention_2", None)

        assert kwargs == {}, f"Unexpected kwargs: {kwargs}"

        accelerator_kwargs = InitProcessGroupKwargs(timeout=timedelta(weeks=52))
        accelerator = Accelerator(kwargs_handlers=[accelerator_kwargs])
        self.accelerator = accelerator

        if accelerator.num_processes > 1:
            self._device = torch.device(f"cuda:{accelerator.local_process_index}")
            self.device_map = f"cuda:{accelerator.local_process_index}"
        elif accelerator.num_processes == 1 and device_map == "auto":
            self._device = torch.device(device)
            self.device_map = device_map
        else:
            self._device = torch.device(f"cuda:{accelerator.local_process_index}")
            self.device_map = f"cuda:{accelerator.local_process_index}"

        llava_model_args = {
            "multimodal": True,
        }

        if customized_config is not None:
            llava_model_args["customized_config"] = customized_config

        if attn_implementation is not None:
            llava_model_args["attn_implementation"] = attn_implementation

        if use_flash_attention_2 is not None:
            llava_model_args["use_flash_attention_2"] = use_flash_attention_2

        model_name = model_name if model_name is not None else get_model_name_from_path(pretrained)

        try:
            self._tokenizer, self._model, self._image_processor, self._max_length = (
                load_pretrained_model(
                    pretrained,
                    None,
                    model_name,
                    device_map=self.device_map,
                    **llava_model_args,
                )
            )
        except TypeError:
            # Some LLaVA versions do not accept multimodal/custom attention args.
            llava_model_args.pop("multimodal", None)
            self._tokenizer, self._model, self._image_processor, self._max_length = (
                load_pretrained_model(
                    pretrained,
                    None,
                    model_name,
                    device_map=self.device_map,
                    **llava_model_args,
                )
            )

        # =========================================================
        # 1. Enable VisionZip
        # =========================================================
        patched_model = visionzip(
            self.model,
            dominant=self.dominant,
            contextual=self.contextual,
        )

        if patched_model is not None:
            self._model = patched_model

        eval_logger.info(
            f"[VisionZip] enabled | dominant={self.dominant}, "
            f"contextual={self.contextual}, "
            f"attn_num_visual_tokens={self.attn_num_visual_tokens}"
        )

        # =========================================================
        # 2. Compute text reweight strength
        # =========================================================
        # Count-aware additive logit suppression:
        #   x' = x - gamma_l
        #   gamma_l = beta * log(N0 / K) * layer_weight_l
        #
        # Here K is the number of retained visual tokens after VisionZip,
        # normally dominant + contextual unless attn_num_visual_tokens is set.
        if self.attn_text_reweight:
            if self.attn_use_count_aware_bias:
                ratio = float(self.attn_original_visual_tokens) / max(float(self.attn_num_visual_tokens), 1.0)
                self.attn_gamma = float(self.attn_beta) * math.log(max(ratio, 1.0))
            else:
                # Compatibility mode: use a user-provided constant additive penalty.
                self.attn_gamma = float(self.attn_text_bias)
        else:
            self.attn_gamma = 0.0

        # =========================================================
        # 3. Patch LLaMA attention forward
        # =========================================================
        # The same attention patch now supports two operations:
        #   (a) text-key reweighting;
        #   (b) final-layer visual-token key dropping.
        # They can be enabled independently or together.
        self.use_vdrop = int(self.vdrop_final_layers) > 0

        if self.attn_text_reweight or self.use_vdrop:
            effective_reweight_layers = self.attn_reweight_layers if self.attn_text_reweight else "none"
            effective_text_bias = self.attn_gamma if self.attn_text_reweight else 0.0

            enable_text_attention_reweight_all_layers(
                model=self.model,
                text_bias=effective_text_bias,
                key_scope=self.attn_key_scope,
                query_scope=self.attn_query_scope,
                collect_vnv=False,
                stats_query_scope="answer",
                reweight_layers=effective_reweight_layers,
                reweight_profile=self.attn_reweight_profile,
                reweight_mean=self.attn_reweight_mean,
                reweight_variance=self.attn_reweight_variance,
                reweight_sigma=self.attn_reweight_sigma,
                reweight_min_weight=self.attn_reweight_min_weight,
                visual_drop_final_layers=self.vdrop_final_layers,
            )
            reset_attention_vnv_stats(self.model)

            if self.attn_text_reweight:
                eval_logger.info(
                    f"[Layer-wise Count-aware Reweight] enabled | beta={self.attn_beta} | "
                    f"N0={self.attn_original_visual_tokens} | "
                    f"K={self.attn_num_visual_tokens} | "
                    f"base_logit_penalty={self.attn_gamma:.6f} | "
                    f"key_scope={self.attn_key_scope} | "
                    f"query_scope={self.attn_query_scope} | "
                    f"profile={self.attn_reweight_profile} | "
                    f"layers={self.attn_reweight_layers} | "
                    f"mean={self.attn_reweight_mean} | "
                    f"variance={self.attn_reweight_variance} | "
                    f"sigma={self.attn_reweight_sigma} | "
                    f"min_weight={self.attn_reweight_min_weight}"
                )
            else:
                eval_logger.info("[Reweight] disabled")

            if self.use_vdrop:
                eval_logger.info(
                    f"[Final-layer Visual Token Drop] enabled | "
                    f"vdrop_final_layers={self.vdrop_final_layers} | "
                    f"num_visual_tokens={self.attn_num_visual_tokens}"
                )
            else:
                eval_logger.info("[Final-layer Visual Token Drop] disabled")
        else:
            eval_logger.info("[Reweight] disabled")
            eval_logger.info("[Final-layer Visual Token Drop] disabled")

        self._config = self._model.config
        self.model.eval()

        if tie_weights:
            self.model.tie_weights()

        self.truncation = truncation
        self.batch_size_per_gpu = int(batch_size)
        self.conv_template = conv_template
        self.use_cache = use_cache
        self.truncate_context = truncate_context

        # The per-call attention context currently stores one visual span from input_ids[0].
        # Therefore batch generation with different prompt lengths is unsafe.
        if (self.attn_text_reweight or self.use_vdrop) and self.batch_size_per_gpu != 1:
            eval_logger.warning(
                "[VisionZip+Reweight/VDrop] Forcing batch_size=1 because attention span "
                "alignment is only safe for one sample per forward."
            )
            self.batch_size_per_gpu = 1

        if accelerator.num_processes > 1:
            assert accelerator.distributed_type in [
                DistributedType.FSDP,
                DistributedType.MULTI_GPU,
                DistributedType.DEEPSPEED,
            ], "Unsupported distributed type provided. Only DDP/FSDP/DeepSpeed are supported."

            if accelerator.distributed_type == DistributedType.DEEPSPEED:
                ds_kwargs = {
                    "train_micro_batch_size_per_gpu": self.batch_size_per_gpu,
                    "train_batch_size": self.batch_size_per_gpu
                    * accelerator.num_processes,
                }
                AcceleratorState().deepspeed_plugin.deepspeed_config_process(
                    must_match=True, **ds_kwargs
                )
                eval_logger.info(
                    "Detected DistributedType.DEEPSPEED. Make sure you run accelerate config "
                    "and set zero stage to 0."
                )

            if accelerator.distributed_type in [
                DistributedType.FSDP,
                DistributedType.DEEPSPEED,
            ]:
                self._model = accelerator.prepare(self.model)
            else:
                self._model = accelerator.prepare_model(
                    self.model, evaluation_mode=True
                )

            self.accelerator = accelerator

            if self.accelerator.is_local_main_process:
                eval_logger.info(
                    f"Using {accelerator.num_processes} devices with data parallelism"
                )

            self._rank = self.accelerator.local_process_index
            self._world_size = self.accelerator.num_processes

        elif accelerator.num_processes == 1 and device_map == "auto":
            eval_logger.info(
                f"Using {accelerator.num_processes} devices with tensor parallelism"
            )
            self._rank = 0
            self._world_size = 1

        else:
            eval_logger.info(f"Using single device: {self._device}")
            self.model.to(self._device)
            self._rank = 0
            self._world_size = 1

    @property
    def config(self):
        return self._config

    @property
    def tokenizer(self):
        return self._tokenizer

    @property
    def model(self):
        if hasattr(self, "accelerator"):
            return self.accelerator.unwrap_model(self._model)
        return self._model

    @property
    def eot_token_id(self):
        return self.tokenizer.eos_token_id

    @property
    def max_length(self):
        return self._max_length

    @property
    def batch_size(self):
        return self.batch_size_per_gpu

    @property
    def device(self):
        return self._device

    @property
    def rank(self):
        return self._rank

    @property
    def world_size(self):
        return self._world_size

    def pad_sequence(self, input_ids, batch_first, padding_value):
        if self.tokenizer.padding_side == "left":
            input_ids = [torch.flip(_input_ids, [0]) for _input_ids in input_ids]

        input_ids = torch.nn.utils.rnn.pad_sequence(
            input_ids,
            batch_first=batch_first,
            padding_value=padding_value,
        )

        if self.tokenizer.padding_side == "left":
            input_ids = torch.flip(input_ids, [1])

        return input_ids

    def tok_encode(
        self,
        string: str,
        left_truncate_len=None,
        add_special_tokens=None,
    ) -> List[int]:
        add_special_tokens = False if add_special_tokens is None else add_special_tokens
        encoding = self.tokenizer.encode(
            string,
            add_special_tokens=add_special_tokens,
        )
        if left_truncate_len:
            encoding = encoding[-left_truncate_len:]
        return encoding

    def tok_decode(self, tokens):
        try:
            return self.tokenizer.decode(tokens)
        except Exception:
            return self.tokenizer.decode([tokens])

    def flatten(self, input):
        if not input or any(i is None for i in input):
            return []
        new_list = []
        for i in input:
            if i:
                for j in i:
                    new_list.append(j)
        return new_list

    def _make_reweight_context(self, input_ids):
        if not self.attn_text_reweight and not self.use_vdrop:
            return nullcontext()

        if input_ids.dim() == 2 and input_ids.shape[0] != 1:
            raise RuntimeError(
                "Reweight/VDrop context is only safe for batch_size=1 because visual/text "
                "spans are inferred from one sequence. Please run lmms_eval with --batch_size 1."
            )

        return text_attention_bias_context(
            model=self.model,
            input_ids=input_ids,
            image_token_index=IMAGE_TOKEN_INDEX,
            num_visual_tokens=self.attn_num_visual_tokens,
            prompt_input_len=input_ids.shape[1],
            text_bias=self.attn_gamma if self.attn_text_reweight else 0.0,
            key_scope=self.attn_key_scope,
            query_scope=self.attn_query_scope,
            collect_vnv=False,
            stats_query_scope="answer",
        )

    def _build_prompt_with_conv(self, question: str, answer=None) -> str:
        if "llama_3" in self.conv_template:
            conv = copy.deepcopy(conv_templates[self.conv_template])
        else:
            conv = conv_templates[self.conv_template].copy()

        conv.append_message(conv.roles[0], question)
        conv.append_message(conv.roles[1], answer)
        return conv.get_prompt()

    def loglikelihood(self, requests: List[Instance]) -> List[Tuple[float, bool]]:
        res = []
        pbar = tqdm(
            total=len(requests),
            disable=(self.rank != 0),
            desc="Model Responding",
        )

        for contexts, doc_to_target, doc_to_visual, doc_id, task, split in [
            reg.args for reg in requests
        ]:
            if isinstance(doc_to_target, str):
                continuation = doc_to_target
            else:
                continuation = doc_to_target(self.task_dict[task][split][doc_id])

            visuals = [doc_to_visual(self.task_dict[task][split][doc_id])]
            visuals = self.flatten(visuals)
            image_sizes = [[visual.size[0], visual.size[1]] for visual in visuals]

            if visuals:
                image = process_images(visuals, self._image_processor, self._config)
                if isinstance(image, list):
                    image = [
                        _image.to(dtype=torch.float16, device=self.device)
                        for _image in image
                    ]
                else:
                    image = image.to(dtype=torch.float16, device=self.device)
            else:
                image = None

            prompts_input = contexts[0] if isinstance(contexts, list) else contexts

            if image is not None and len(image) != 0 and DEFAULT_IMAGE_TOKEN not in prompts_input:
                image_tokens = [DEFAULT_IMAGE_TOKEN] * len(visuals)
                image_tokens = " ".join(image_tokens)
                prompts_input = image_tokens + "\n" + prompts_input

            prompt_context = self._build_prompt_with_conv(prompts_input, answer=None)

            contxt_id = tokenizer_image_token(
                prompt_context,
                self.tokenizer,
                IMAGE_TOKEN_INDEX,
                return_tensors="pt",
            ).unsqueeze(0).to(self.device)

            prompt_full = self._build_prompt_with_conv(prompts_input, answer=continuation)

            input_ids = tokenizer_image_token(
                prompt_full,
                self.tokenizer,
                IMAGE_TOKEN_INDEX,
                return_tensors="pt",
            ).unsqueeze(0).to(self.device)

            labels = input_ids.clone()
            labels[0, : contxt_id.shape[1]] = -100
            labels[labels == IMAGE_TOKEN_INDEX] = -100

            with torch.inference_mode():
                with self._make_reweight_context(contxt_id):
                    outputs = self.model(
                        input_ids=input_ids,
                        labels=labels,
                        images=image,
                        use_cache=False,
                        image_sizes=image_sizes,
                    )

            logits = outputs["logits"]

            # lmms-eval expects log-likelihood. For a causal LM, logits[:, t]
            # predicts input_ids[:, t+1]. Therefore we compute the summed NLL on
            # shifted logits/labels, and return its negative value.
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()

            nll = torch.nn.functional.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
                reduction="sum",
            )
            loglikelihood = -float(nll.item())

            # Greedy check must use the same causal shift.
            cont_toks = input_ids[:, contxt_id.shape[1] :]
            if cont_toks.numel() == 0:
                max_equal = True
            else:
                greedy_tokens = logits[
                    :, contxt_id.shape[1] - 1 : input_ids.shape[1] - 1, :
                ].argmax(dim=-1)
                max_equal = (greedy_tokens == cont_toks).all()

            res.append((loglikelihood, bool(max_equal)))
            pbar.update(1)

        pbar.close()
        return res

    def generate_until(self, requests: List[Instance]) -> List[str]:
        res = []

        def _collate(x):
            toks = self.tok_encode(x[0])
            return -len(toks), x[0]

        re_ords = utils.Collator(
            [reg.args for reg in requests],
            _collate,
            grouping=True,
        )

        chunks = re_ords.get_batched(n=self.batch_size, batch_fn=None)

        num_iters = (
            len(requests) // self.batch_size
            if len(requests) % self.batch_size == 0
            else len(requests) // self.batch_size + 1
        )

        pbar = tqdm(
            total=num_iters,
            disable=(self.rank != 0),
            desc="Model Responding",
        )

        for chunk in chunks:
            contexts, all_gen_kwargs, doc_to_visual, doc_id, task, split = zip(*chunk)

            task = task[0]
            split = split[0]

            batched_visuals = [
                doc_to_visual[0](self.task_dict[task][split][ids])
                for ids in doc_id
            ]
            flattened_visuals = self.flatten(batched_visuals)

            gen_kwargs = dict(all_gen_kwargs[0])

            until = [self.tok_decode(self.eot_token_id)]
            if "until" in gen_kwargs:
                until = gen_kwargs.pop("until")
                if isinstance(until, str):
                    until = [until]
                elif not isinstance(until, list):
                    raise ValueError(
                        f"Expected gen_kwargs['until'] to be str/list, got {type(until)}"
                    )

            if (
                "image_aspect_ratio" in gen_kwargs
                and "image_aspect_ratio" not in self._config.__dict__
            ):
                self._config.image_aspect_ratio = gen_kwargs.pop("image_aspect_ratio")
                eval_logger.info(
                    f"Setting image aspect ratio: {self._config.image_aspect_ratio}"
                )

            if flattened_visuals:
                image_tensor = process_images(
                    flattened_visuals,
                    self._image_processor,
                    self._config,
                )
                if isinstance(image_tensor, list):
                    image_tensor = [
                        _image.to(dtype=torch.float16, device=self.device)
                        for _image in image_tensor
                    ]
                else:
                    image_tensor = image_tensor.to(
                        dtype=torch.float16,
                        device=self.device,
                    )
            else:
                image_tensor = None

            question_input = []

            for visual, context in zip(batched_visuals, contexts):
                if (
                    image_tensor is not None
                    and len(image_tensor) != 0
                    and DEFAULT_IMAGE_TOKEN not in context
                ):
                    if isinstance(visual, list):
                        image_tokens = [DEFAULT_IMAGE_TOKEN] * len(visual)
                    else:
                        image_tokens = [DEFAULT_IMAGE_TOKEN]
                    image_tokens = " ".join(image_tokens)
                    question = image_tokens + "\n" + context
                else:
                    question = context

                prompt_question = self._build_prompt_with_conv(question, answer=None)
                question_input.append(prompt_question)

            gen_kwargs["image_sizes"] = [
                flattened_visuals[idx].size for idx in range(len(flattened_visuals))
            ]

            if "max_new_tokens" not in gen_kwargs:
                gen_kwargs["max_new_tokens"] = 16
            if "temperature" not in gen_kwargs:
                gen_kwargs["temperature"] = 0
            if "top_p" not in gen_kwargs:
                gen_kwargs["top_p"] = None
            if "num_beams" not in gen_kwargs:
                gen_kwargs["num_beams"] = 1

            input_ids_list = [
                tokenizer_image_token(
                    prompt,
                    self.tokenizer,
                    IMAGE_TOKEN_INDEX,
                    return_tensors="pt",
                )
                for prompt in question_input
            ]

            pad_token_ids = (
                self.tokenizer.pad_token_id
                if self.tokenizer.pad_token_id is not None
                else self.tokenizer.eos_token_id
            )

            input_ids = self.pad_sequence(
                input_ids_list,
                batch_first=True,
                padding_value=pad_token_ids,
            ).to(self.device)

            attention_masks = input_ids.ne(pad_token_ids).to(self.device)

            # Build generation kwargs without passing None values that may cause
            # version-specific warnings/errors in transformers.
            generation_kwargs = {
                "attention_mask": attention_masks,
                "pad_token_id": pad_token_ids,
                "images": image_tensor,
                "image_sizes": gen_kwargs["image_sizes"],
                "do_sample": True if gen_kwargs["temperature"] > 0 else False,
                "num_beams": gen_kwargs["num_beams"],
                "max_new_tokens": gen_kwargs["max_new_tokens"],
                "use_cache": self.use_cache,
            }
            if gen_kwargs.get("temperature", 0) is not None:
                generation_kwargs["temperature"] = gen_kwargs["temperature"]
            if gen_kwargs.get("top_p", None) is not None:
                generation_kwargs["top_p"] = gen_kwargs["top_p"]

            try:
                with torch.inference_mode():
                    with self._make_reweight_context(input_ids):
                        cont = self.model.generate(
                            input_ids,
                            **generation_kwargs,
                        )

                if cont.shape[1] > input_ids.shape[1]:
                    gen_ids = cont[:, input_ids.shape[1] :]
                else:
                    gen_ids = cont

                text_outputs = self.tokenizer.batch_decode(
                    gen_ids,
                    skip_special_tokens=True,
                )
                text_outputs = [_apply_until(x, until) for x in text_outputs]

            except Exception as e:
                eval_logger.error(f"Error {e} in generating")
                raise e

            res.extend(text_outputs)

            self.cache_hook.add_partial(
                "generate_until",
                (contexts[0], gen_kwargs),
                text_outputs,
            )

            pbar.update(1)

        res = re_ords.get_original(res)

        pbar.close()
        return res

    def generate_until_multi_round(self, requests) -> List[str]:
        raise NotImplementedError("TODO: Implement multi-round generation for LLaVA")
