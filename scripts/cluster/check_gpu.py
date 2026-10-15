"""A short check that the environment, the GPU and the model cache work: the versions, the GPU, the load
time (Qwen3-32B: 2.5 to 11 minutes so far), which weights and chat template were loaded (llm/loading.model_identity:
the commit of the cache snapshot, as every run.json records it) and one open answer (the project's own prompt,
authorship/questions/open.py).

    python scripts/cluster/check_gpu.py [MODEL]      (MODEL: a config/models.yaml name; default base.yaml model.default)
"""

import time

from elm import cli
from elm.common.config import model_spec


def main() -> None:
    ap = cli.parser(__doc__)
    ap.add_argument("model", nargs="?", default=None,
                    help="a model name from config/models.yaml (default: base.yaml model.default); not a Hugging Face id")
    args = ap.parse_args()
    with cli.clean_exit():
        spec = model_spec(args.model)          # an unknown name is refused with the list of known ones

    import torch  # (after the arguments and the name, so --help and a wrong name are instant)
    import transformers

    from elm.authorship.questions.open import open_messages
    from elm.llm.chat import render_chat
    from elm.llm.generation import generate_greedy
    from elm.llm.loading import ModelIdentityError, load_model, model_identity

    print("torch", torch.__version__, "| cuda build", torch.version.cuda, "| gpu available", torch.cuda.is_available())
    print("gpu:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none", "| transformers", transformers.__version__)
    t = time.time()
    model, tok = load_model(spec["hf_id"])
    print(f"loaded {spec['name']} ({spec['hf_id']}) in {time.time() - t:.1f} s")
    try:
        print("model identity:", model_identity(model, tok))
    except ModelIdentityError as e:
        print(f"model identity: ERROR: {e}")
    text = render_chat(tok, open_messages("Attention Is All You Need", 2017))
    t = time.time()
    print("answer:", repr(generate_greedy(model, tok, text)), f"({time.time() - t:.1f} s)")


if __name__ == "__main__":
    main()
