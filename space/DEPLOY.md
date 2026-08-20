# Deploying the demo as a Hugging Face Space

The Space serves this repository, so the modified `moge/` package ships with it.

1. Create a Space (SDK: Gradio) at https://huggingface.co/new-space, then set its
   hardware to ZeroGPU in *Settings → Hardware*. Hosting a ZeroGPU Space needs a
   PRO or Enterprise account; free accounts in good standing may host two.

2. Copy the three Space files to the repository root:

   ```bash
   cp space/app.py space/requirements.txt space/README.md .
   ```

   `README.md` is overwritten by the Space card, so keep the original MoGe README
   if you still need it. `app.py` and `requirements.txt` must sit at the root.

3. Push the repository to the Space remote:

   ```bash
   git remote add space https://huggingface.co/spaces/<user>/<space-name>
   git add app.py requirements.txt README.md
   git commit -m "feat: add hugging face space entry point"
   git push space HEAD:main
   ```

   Authenticate with a write token (`huggingface-cli login`) when prompted.

## Things to check before going public

- **`constraints.txt` is for the local Windows environment only.** It pins
  `torch==2.8.0+cu129`, which does not exist on PyPI, and a Space build fails on
  it. Do not add it to the Space; `space/requirements.txt` carries the one pin
  that matters there (`opencv-python-headless<5`).

- **The Space serves MoGe-3 ViT-L** (`Ruicheng/moge-3-vitl`, 1.4 GB), the default
  of `moge/scripts/app.py`. Pass another checkpoint from `space/app.py` to change
  it, e.g. `app.main(['--pretrained', 'Ruicheng/moge-3-vitg'])`.

- **`@spaces.GPU(duration=120)`** covers the Triton compilation on the first
  request. Raise it if cold starts still time out.
