"""Fetch the policy and frozen encoders into their runtime locations."""

from pathlib import Path

from huggingface_hub import hf_hub_download

from .identity import sha256

POLICIES = {
    "base": "bf47181178c78ad17d948c9254fe493d4c4fe9312cbfce6b17717020aa6d771c",
    "rmbench": "ca064e8153318a189e1743409ee215176f3f0f281c732ba78a3dc4930c2519dd",
    "robomemarena": "299c5b83ee18f72b47288d222133deb14beecea795ed28d8d50163e82d300db7",
}
WAN = "Wan-AI/Wan2.2-TI2V-5B"
PHOENIX = "OpenPhoenix/Phoenix-Encoders"
REVISIONS = {
    WAN: "921dbaf3f1674a56f47e83fb80a34bac8a8f203e",
    PHOENIX: "b076628a20d1a2703fe569298cedc73e6a1a2feb",
}
ENCODERS = [
    (PHOENIX, "dino110k.pt", "phoenix/encoder.pt"),
    (PHOENIX, "csvae.pt", "phoenix/csvae.pt"),
    (WAN, "Wan2.2_VAE.pth", "vae/Wan2.2_VAE.pth"),
    (WAN, "models_t5_umt5-xxl-enc-bf16.pth", "text/models_t5_umt5-xxl-enc-bf16.pth"),
    *[
        (WAN, f"google/umt5-xxl/{f}", f"text/tokenizer/{f}")
        for f in (
            "spiece.model",
            "special_tokens_map.json",
            "tokenizer.json",
            "tokenizer_config.json",
        )
    ],
]


def download(targets, root):
    for name in dict.fromkeys(targets):
        if name == "encoders":
            for repo, filename, target in ENCODERS:
                path = Path(root) / "pretrained" / target
                if path.is_file():
                    continue
                source = hf_hub_download(repo, filename, revision=REVISIONS[repo])
                path.parent.mkdir(parents=True, exist_ok=True)
                if path.is_symlink():
                    if path.resolve() != Path(source).resolve():
                        raise FileExistsError(path)
                else:
                    path.symlink_to(Path(source).resolve())
                print(path)
        else:
            filename = f"worldmemory-{name}.safetensors"
            folder = Path(root) / "checkpoints"
            path = folder / filename
            if not path.is_file():
                hf_hub_download("liujiahao2077/WorldMemory", filename, local_dir=folder)
            if sha256(path) != POLICIES[name]:
                raise ValueError(f"Unexpected SHA-256 for {path}")
            print(f"{path}  [verified]")
