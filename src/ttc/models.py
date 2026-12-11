"""Policy (vLLM) và PRM Skywork. Chỉ chạy trên GPU; thư viện nặng được import khi tạo model."""
import glob
import os

SYSTEM = "Please reason step by step, and put your final answer within \\boxed{}."


class Policy:
    def __init__(self, model, seed=0, tensor_parallel_size=1, gpu_memory_utilization=0.6,
                 max_num_seqs=256):
        from vllm import LLM
        self.llm = LLM(model=model, dtype="half", seed=seed, max_model_len=4096,
                       tensor_parallel_size=tensor_parallel_size, max_num_seqs=max_num_seqs,
                       gpu_memory_utilization=gpu_memory_utilization, enable_prefix_caching=False,
                       disable_custom_all_reduce=tensor_parallel_size > 1)
        self.tokenizer = self.llm.get_tokenizer()

    def prompt(self, problem):
        messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": problem}]
        return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def generate(self, queries, n=1, temperature=0.8, max_tokens=1024, stop=None):
        from vllm import SamplingParams
        params = SamplingParams(n=n, temperature=temperature, max_tokens=max_tokens,
                                stop=[stop] if stop else None, include_stop_str_in_output=bool(stop))
        outputs = self.llm.generate([self.prompt(p) + prefix for p, prefix in queries], params, use_tqdm=False)
        return [[{"text": c.text, "ntok": len(c.token_ids), "finish": c.finish_reason,
                  # dừng vì EOS, không phải vì gặp chuỗi `stop`
                  "eos": c.finish_reason == "stop" and c.stop_reason is None}
                 for c in o.outputs] for o in outputs]


# ----- Ba hàm dưới đây lấy từ SkyworkAI/skywork-o1-prm-inference, model_utils/io_utils.py -----

def prepare_input(problem, response, tokenizer, step_token):
    prompt_ids = tokenizer.encode(tokenizer.bos_token + problem + "\n")
    response_ids, reward_flags = [], [0] * len(prompt_ids)
    step_token_id = tokenizer.encode(step_token)[-1]
    for step in response.split(step_token):
        step_ids = (tokenizer.encode(step) if step != "" else []) + [step_token_id]
        response_ids.extend(step_ids)
        reward_flags.extend([0] * (len(step_ids) - 1) + [1])
    return prompt_ids + response_ids, reward_flags


def pad_batch(input_ids, reward_flags, pad_token_id):
    import torch
    pad = torch.nn.utils.rnn.pad_sequence
    return (pad([torch.LongTensor(x) for x in input_ids], batch_first=True, padding_value=pad_token_id),
            pad([torch.LongTensor([1] * len(x)) for x in input_ids], batch_first=True, padding_value=0),
            pad([torch.LongTensor(x) for x in reward_flags], batch_first=True, padding_value=0))


def derive_step_rewards(rewards, reward_flags):
    return [rewards[i][reward_flags[i] == 1].tolist() for i in range(rewards.shape[0])]


# ---------------------------------------------------------------------------------------------

class PRM:
    """Transformer của Skywork PRM cộng value head Linear(hidden, 1) rồi sigmoid.

    Không dùng wrapper trong repo gốc vì có thể không tương thích transformers mới; bỏ LM head
    để tiết kiệm bộ nhớ.
    """

    def __init__(self, model, tokens_per_batch=16000):
        import torch
        from huggingface_hub import snapshot_download
        from transformers import AutoTokenizer

        self.path = snapshot_download(model)
        self.device = "cuda:1" if torch.cuda.device_count() > 1 else "cuda:0"
        self.tokens_per_batch = tokens_per_batch
        self.tokenizer = AutoTokenizer.from_pretrained(self.path, trust_remote_code=True)
        if self.tokenizer.bos_token is None:
            self.tokenizer.bos_token = self.tokenizer.pad_token or "<|endoftext|>"
        self._load(torch.float16)

        good, bad = self.score(["What is $1+1$?"] * 2,
                               ["$1+1=2$.\nThe answer is $\\boxed{2}$.", "$1+1=3$.\nThe answer is $\\boxed{3}$."])
        if good[-1] != good[-1]:  # NaN: fp16 tràn số
            self._load(torch.float32)
            good, bad = self.score(["What is $1+1$?"] * 2,
                                   ["$1+1=2$.\nThe answer is $\\boxed{2}$.",
                                    "$1+1=3$.\nThe answer is $\\boxed{3}$."])
        print(f"Kiểm tra PRM: lời đúng {good[-1]:.3f}, lời sai {bad[-1]:.3f}", flush=True)
        assert good[-1] > bad[-1], "PRM không phân biệt được đúng/sai, kiểm tra lại cách nạp"

    def _load(self, dtype):
        """Đọc thẳng state dict. from_pretrained với file .bin này mất gần 9 phút trên Kaggle."""
        import torch
        from transformers import AutoConfig, AutoModel

        state = self._read_state()
        config = AutoConfig.from_pretrained(self.path)
        default = torch.get_default_dtype()
        torch.set_default_dtype(dtype)
        try:
            with torch.device(self.device):
                self.body = AutoModel.from_config(config, torch_dtype=dtype).eval()  # transformer, không có LM head
        finally:
            torch.set_default_dtype(default)
        # strict: thiếu hay thừa trọng số nào cũng báo lỗi
        self.body.load_state_dict({k[len("model."):]: v for k, v in state.items() if k.startswith("model.")})
        head = {k: v for k, v in state.items() if "v_head" in k}
        assert head, "không tìm thấy trọng số v_head"
        weight = next(v for k, v in head.items() if k.endswith("weight"))
        bias = next(v for k, v in head.items() if k.endswith("bias"))
        self.v_head = torch.nn.Linear(weight.shape[1], weight.shape[0])
        with torch.no_grad():
            self.v_head.weight.copy_(weight.float())
            self.v_head.bias.copy_(bias.float())
        self.v_head.to(self.device).eval()

    def _read_state(self):
        import torch
        from safetensors.torch import load_file

        state = {}
        for path in glob.glob(os.path.join(self.path, "*.safetensors")):
            state.update(load_file(path))
        if not state:
            for path in glob.glob(os.path.join(self.path, "*.bin")):
                state.update(torch.load(path, map_location="cpu", weights_only=True))
        assert state, f"không có file trọng số trong {self.path}"
        return state

    def score(self, problems, solutions):
        """Điểm (xác suất đúng) tại cuối mỗi bước; mỗi dòng không rỗng là một bước."""
        import torch

        feats = []
        for problem, text in zip(problems, solutions):
            lines = "\n".join(l.strip() for l in text.strip().split("\n") if l.strip())
            feats.append(prepare_input(problem, lines, self.tokenizer, "\n"))
        # Gom batch theo độ dài để đỡ tốn bộ nhớ cho padding
        batches, current = [], []
        for k in sorted(range(len(feats)), key=lambda k: len(feats[k][0])):
            if current and len(feats[k][0]) * (len(current) + 1) > self.tokens_per_batch:
                batches.append(current)
                current = []
            current.append(k)
        if current:
            batches.append(current)

        out = [None] * len(feats)
        with torch.inference_mode():
            for batch in batches:
                ids, mask, flags = pad_batch([feats[k][0] for k in batch], [feats[k][1] for k in batch],
                                             self.tokenizer.pad_token_id)
                hidden = self.body(input_ids=ids.to(self.device),
                                   attention_mask=mask.to(self.device)).last_hidden_state
                probs = torch.sigmoid(self.v_head(hidden.float()).squeeze(-1)).cpu()
                for k, scores in zip(batch, derive_step_rewards(probs, flags)):
                    out[k] = scores
        return out
