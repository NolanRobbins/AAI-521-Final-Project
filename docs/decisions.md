# Decision Log

Key design decisions, with the evidence behind them. Newest last.

## D1 — Pretrained model per task (2026-11-23)

| Task | Primary model | Comparison | Why |
|---|---|---|---|
| Denoise | **SCUNet** real-PSNR (`deepinv/scunet`) | DRUNet (`deepinv/drunet`) | SCUNet is *blind* (no noise-level input), which suits film grain of unknown strength in the web app. DRUNet needs σ but is the strongest Gaussian reference. ~9M params, so fine-tuning fits on a 16 GB GPU. |
| Inpaint | **Stable Diffusion 1.5 Inpainting** + LoRA (`stable-diffusion-v1-5/stable-diffusion-inpainting`) | Big-LaMa (`fashn-ai/LaMa`), OpenCV Telea | SD is the generative model named in the extra-credit spec. LoRA keeps fine-tuning feasible in fp16. LaMa is the strongest non-diffusion baseline for thin damage. |
| Colorize | **DDColor** ConvNeXt-L (`piddnad/ddcolor_modelscope`) | DDColor-tiny | State-of-the-art automatic colorization (ICCV 2023). It predicts only Lab *ab*, so luminance detail is preserved. Tiny is used for fast local ablations. |
| Super-res | **Swin2SR x4 real-world** (`caidas/swin2SR-realworld-sr-x4-64-bsrgan-psnr`) | Bicubic | Native to `transformers`. It was trained on BSRGAN real-world degradations, which are closer to old scans than bicubic-only models. |

The comparison against Microsoft's *Bringing Old Photos Back to Life* (Wan et al., 2020)
runs in its own environment and is scored on a dedicated `denoise_inpaint` task (D13).

## D2 — DOCUMERICA from Wikimedia Commons instead of Flickr

The Flickr API requires a key. NARA mirrors the full DOCUMERICA series to Commons, where
32,367 files collapse to **15,887 unique NARA ids** (each photo appears as both `.jpg` and
`.tif`). We sample 6,400 photos with a fixed seed, matching the status-update plan.

## D3 — LoC images: IIIF `full/full` + local area downscale to 2048 px

* Item JSON exposes only derivatives of 1024 px or less. Masters are 40–100 MB TIFFs
  (about 75 GB for the colour collection).
* The LoC IIIF server renders a master at full resolution (e.g. 4698×3280) but
  **returns HTTP 500 for every server-side scaling request** (tested: `!w,h`, `w,`,
  `pct:`).
* The full renders are JPEG at roughly quality 50 (mean luma quantiser about 29). Area
  downscaling by about 2.3× to 2048 px averages away most 8×8 block artifacts, giving
  better ground truth than the 1024 px derivative at about 0.3–0.6 MB per image.
* The search API refuses paging beyond 100,000 results, so B&W random-page sampling is
  capped at that depth.

## D4 — Data root outside the repository

The repo lives in a synced folder (OneDrive). Datasets (several GB) and checkpoints go to
`$AAI521_DATA_ROOT`, which is a local folder on Windows and a Drive path on Colab.
Python environments are also kept outside the synced folder.

## D5 — Leakage-safe splits by group

FSA/OWI and DOCUMERICA contain bracketed or consecutive frames of the same scene. Images
are linked when their 64-bit pHash differs by ≤ 8 bits, or when they share an archive id
or a normalised caption within the same source. Whole connected components are assigned
to train/val/test (80/10/10).

## D6 — Zero-shot findings that motivate fine-tuning (smoke test, 1 image)

| Task | Model | PSNR in → out (dB) |
|---|---|---|
| Denoise | SCUNet | 34.4 → 37.7 |
| Inpaint | LaMa | 19.8 → 50.6 |
| Inpaint | SD 1.5 inpaint | 19.8 → 32.7 |
| Super-res ×4 | bicubic / Swin2SR | 29.6 / 29.3 |

* **Swin2SR is no better than bicubic zero-shot.** Its BSRGAN training degradations do
  not match film scans. This is the clearest case for fine-tuning.
* **SD inpainting redraws thin scratches as dark lines** unless the mask is dilated. The
  UNet sees the mask at 1/8 resolution, so 1–4 px scratches vanish from the latent
  mask. We dilate by 6 px at working resolution and composite only that region back.
  Fine-tuning on scratch-like masks should reduce the need for dilation.
* **Colorization PSNR is below the grey input** and **DDColor fails on context-free
  crops** (a 512 px crop of sky gave a saturated orange blob). Colorization must be
  evaluated on whole images with perceptual and colourfulness metrics, not PSNR alone.
* **FSA/OWI "clean" targets are faded Kodachrome**: low saturation, warm cast.
  Fine-tuning colorization on them teaches period-faithful but faded colour; DOCUMERICA
  (1970s colour) partly offsets this. The report should discuss this trade-off.
* Slide-mount borders are common, so curation records border boxes and drops images
  whose borders exceed 25% of a side.

## D7 — Curation and split results (2026-11-23)

Downloaded: FSA/OWI colour 1,615 of 1,623 (8 access-restricted), DOCUMERICA 6,400/6,400,
FSA/OWI B&W candidate pool 300/300, NVIDIA masks 12,000, DIV2K 100.

| Source | Downloaded | blurry | borders | near-grey | noisy | too small | **Kept** |
|---|---|---|---|---|---|---|---|
| FSA/OWI colour | 1,615 | 68 | 30 | 6 | 74 | 27 | **1,410** |
| DOCUMERICA | 6,400 | 233 | 355 | 4 | 310 | 9 | **5,489** |

Kept images form 6,045 groups. 5,513 are singletons; the largest has 12 images, all
genuine same-scene shoots (e.g. "Civil Air Patrol Base, Bar Harbor, Maine"), so the
pHash ≤ 8 + caption rule is not over-merging.

| Split | FSA/OWI colour | DOCUMERICA | Total |
|---|---|---|---|
| train | 1,146 | 4,375 | 5,521 |
| val | 132 | 557 | 689 |
| test | 132 | 557 | 689 |

## D8 — Fine-tuning design (2026-11-23)

* **One trainer, per-task adapters** (`restoration.training`). Degraded/clean pairs are
  synthesised on the fly, so every epoch sees new damage; validation pairs are seeded by
  index and fixed. The trainer validates at **step 0**, so each run records the classical
  baseline, the zero-shot model and the fine-tuned model on identical data.
* **Transfer-learning strategy.** SCUNet, Swin2SR and DDColor are fully fine-tuned at a
  low LR (1–2e-5, cosine schedule with warm-up) to adapt rather than overwrite their
  priors. SD 1.5 inpainting uses **LoRA** (r = 16 on attention projections; 3.2M of 860M
  parameters, LR 1e-4).
* **Losses.** Charbonnier for denoising; L1 for SR; L1 + 0.5·LPIPS + 0.5·colourfulness-gap
  for colorization (L1 alone regresses toward desaturated means); the standard
  ε-prediction MSE for diffusion. For diffusion, the mask is downsampled to latent
  resolution with **max-pooling** so thin scratches survive.
* **Resumable, pickle-free artefacts.** `best.safetensors` / diffusers LoRA plus
  `last_state.pt` and `metrics.csv`. A disconnected Colab session resumes by rerunning
  the same command.
* **Memory on 16 GB (bf16)**, measured peaks: SCUNet bs 4 = 7.8 GiB, Swin2SR bs 8 =
  11.5 GiB, DDColor-L bs 2 = 7.8 GiB, SD-LoRA bs 2 + gradient checkpointing ≈ 5 GiB.
  Gradient accumulation keeps the effective batch at 8 (4 for SD). The process is
  capped at 95 % of VRAM because the Windows driver otherwise silently spills into
  system RAM (≈ 10× slower) instead of raising OOM.

Smoke runs (64 train / 16 val images, 150 steps; val PSNR in dB):

| Task | Classical baseline | Zero-shot | 150 steps |
|---|---|---|---|
| Denoise (SCUNet) | 26.45 (noisy input) | 33.84 | 35.45 |
| Super-res ×4 (Swin2SR) | 31.87 (bicubic) | 31.44 | 34.01 |
| Colorize (DDColor-L, faded targets) | 19.64 (grey) | 20.85 | 25.28 (LPIPS 0.225 → 0.126) |

## D9 — EDA-driven data revisions

* **Border rule relaxed (25 % → 45 %).** The border detector also fires on dark, low-key
  scenes; dropping them biased the corpus toward daylight. Borders are cropped at load
  time anyway. This recovered 360 images: 7,163 kept → 5,731 / 716 / 716.
* **Dye fading.** FSA/OWI Kodachromes are warm and desaturated (median colourfulness ≈ 27
  vs 43 for DIV2K); many DOCUMERICA Ektachromes have magenta casts. Colorization targets
  get a tempered grey-world + L-stretch + 15 % chroma correction
  (`degradations.correct_fading`), so the model does not learn to paint fading. An ablation
  (colorization trained with vs. without target correction) was planned but not run, so
  the effect of the correction is not measured and is left as future work.
* **The noise estimator responds to texture** (DIV2K scores the "noisiest"), so curation
  uses per-source percentiles, not absolute thresholds.

## D10 — SD inpainting composite fix

Pasting the whole generation-dilated band back damaged intact context. On 12 val images
(zero-shot), pasting only the true hole (+1 px, 2 px feather) with 3 px latent dilation
improved PSNR 28.24 → 30.76 and SSIM 0.886 → 0.915.

OpenCV Telea still scores higher on pixel metrics (PSNR 33.9, hole-PSNR 23.1 vs 20.7).
That is expected: smooth interpolation is mean-seeking, which PSNR rewards on thin
scratches. Inpainting is therefore evaluated **per hole-size bin** and with LPIPS, where
generative fill should win on large holes.

## D11 — Test-set results and the inpainting negative result (2026-11-29)

Full runs (RTX 5060 Ti): SR 6,000, denoise 6,000 (resumed once from step 1500), colorize
4,000, inpaint 3,000 steps. Test split, paired bootstrap 95 % CIs (notebook 03):

| Task | Zero-shot → fine-tuned | Δ [95 % CI] |
|---|---|---|
| Denoise (200 img) | PSNR 34.18 → 35.64 | +1.46 [1.25, 1.68] dB |
| Super-res ×4 (200) | PSNR 31.79 → 33.75 | +1.96 [1.71, 2.21] dB |
| Colorize (200) | LPIPS 0.170 → 0.070 | −0.099 [−0.106, −0.093] |
| Inpaint (100) | LPIPS 0.074 → 0.074 | 0 (step-0 LoRA selected) |
| End to end (100) | LPIPS 0.611 → 0.489 | −0.122 [−0.136, −0.109] |

* **Inpaint LoRA kept at step 0.** Validation LPIPS never improved on zero-shot
  (0.0588 → 0.060–0.063), so selection kept the zero-initialised adapter, which is identical
  to the pretrained model. We report this as a negative result rather than shipping a worse
  checkpoint. Retry candidates: LR 2e-5 and ≥ 64 validation images (16 is too noisy for
  ≈ 0.002 LPIPS differences).
* **Big-LaMa > Telea > SD on fidelity**, with LaMa winning or tying in every
  mask-type and hole-size stratum. SD beats Telea only perceptually, and only on large
  holes and NVIDIA masks. SD stays the pipeline inpainter (generative, promptable;
  see D1). A fidelity-first deployment should route thin damage to LaMa.
* Example PNGs for the notebook figures: `evaluate.py --examples 8` → `outputs/eval_examples/`.

## D12 — Apple-silicon (MPS) support for local inference (2026-11-24)

`restoration.utils.device.default_device()` picks CUDA → MPS → CPU; `empty_cache()` and
`synchronize()` dispatch to `torch.cuda` or `torch.mps`. Tested on an Apple M4 (24 GB),
torch 2.11.0, macOS wheels from PyPI.

* **SD inpainting runs in fp16 on MPS.** It matches fp32 within 3/255 per pixel (no
  NaNs or black images) at half the weight memory, and runs at the same speed.
* **Big-LaMa (TorchScript) runs on MPS as is**, so it needs no CPU fallback.
* **Fine-tuning stays fp32 on MPS** (`resolve_precision`). On a 3-step check, bf16 and
  fp16 autocast trained SCUNet and Swin2SR but were no faster. DDColor fails under
  both (`div_true_strided_float_bfloat` / `_half`: MPS lacks the mixed-dtype kernel).
* **`PYTORCH_ENABLE_MPS_FALLBACK` is not needed**: all four tasks ran with no
  unsupported-op errors.

Web-app timings (512 px input, pretrained weights, warm models; first request adds model
load time):

| Task | MPS (s) | Note |
|---|---|---|
| Denoise (SCUNet) | 0.9 | |
| Inpaint (SD 1.5, 30 steps, fp16) | 42 | ≈ 1.4 s/step |
| Colorize (DDColor-L) | 0.3 | |
| Super-res ×4 (Swin2SR) → 2048 px | 35 | 9 tiles; ≈ 2× faster than CPU |

## D13 — BOPBtL baseline on a `denoise_inpaint` task (2026-11-25)

**Scope.** *Bringing Old Photos Back to Life* (Wan et al., 2020) removes grain and scratches
but neither colorizes nor upscales, so it is compared only with our denoise + inpaint
steps. None of the existing tasks fit (`denoise` has grain only, `inpaint` holes only,
`end_to_end` grey and downsampled inputs), so `evaluate.py --tasks denoise_inpaint` adds one:
test-split colour crops at **512 px** (the inpaint `patch_size`: SD 1.5's native size, the
same crops and masks as the `inpaint` task, and a multiple of 16 so BOPBtL keeps the size),
film grain (`make_denoise_pair`) and then scratches/holes (`make_inpaint_pair`) with the
same procedural/NVIDIA split by index parity. The target is the clean crop. The builder
lives in `restoration.evaluation.denoise_inpaint`, so `evaluate.py` and
`scripts/export_bopbtl_inputs.py` cannot drift.

**Where BOPBtL runs.** On a Mac, CPU, in its own venv (`scripts/run_bopbtl_local.sh`:
`~/bopbtl` at commit `33875ec`, `~/.venvs/bopbtl`, torch 2.11; none of it is in git or our
requirements). We run only its stage 1, the two commands `run.py --with_scratch` issues
(`Global/detection.py --input_size full_size`, then `Global/test.py
--Scratch_and_Quality_restore`, non-HR). Two shims, no edits to their code: `torch.load`
gets `map_location="cpu"` (their checkpoints were saved on CUDA) and `weights_only=False`
(the checkpoints predate that default). Measured: 267 s for 100 images at 512 px (≈ 2.7
s/image including model load), so Colab is unnecessary.

**Fairness choices.**

* **Auto mask vs GT mask.** BOPBtL detects its own scratches, so `ours … (auto mask)`
  (`RestorationPipeline.run(mask=None, auto_mask=True)`) is the fair comparison.
  `ours … (GT mask)` and the classical NLM → Telea row get the true mask and are upper
  bounds.
* **8-bit inputs.** Inputs are rounded to /255 in the builder, so every method sees
  exactly the bytes BOPBtL reads from the exported PNG.
* **Size.** `detection.py` resizes to a multiple of 16 and `test.py` keeps the size, so
  512 px in gives 512 px out and no resampling touches the metrics. Should a size ever
  differ, the loader resizes back (bicubic) and logs each image.
* **Faces off.** `run.py` always runs face detection and enhancement (dlib) after stage 1.
  Our crops are mostly scenes, and stage 1's output is exactly what `run.py`
  writes to `final_output` for an image without faces, so we skip dlib entirely.
* **Fine-tuned rows** appear only when both the denoise and inpaint checkpoints exist (a
  half fine-tuned row would be mislabelled).

**Results.** First 100 test images, seed 521. Mean ± std over images. Zero-shot rows
from 2026-11-25; fine-tuned rows added 2026-12-01 with `evaluate.py --methods fine-tuned`
(the zero-shot rows were kept byte-identical). Each pair of SD rows takes ≈ 2.4 h on MPS.

| Method | PSNR | SSIM | LPIPS ↓ | hole PSNR | s/image |
|---|---|---|---|---|---|
| classical (NLM → Telea), GT mask | 26.45 ± 5.13 | 0.711 | 0.443 | 21.82 | 0.17 (MPS) |
| ours zero-shot, GT mask | 28.25 ± 5.85 | 0.786 | 0.270 | 21.70 | 42.3 (MPS) |
| ours fine-tuned, GT mask | 29.33 ± 6.22 | 0.840 | 0.244 | 22.11 | 43.6 (MPS) |
| ours zero-shot, auto mask | 18.53 ± 7.11 | 0.731 | 0.430 | 8.40 | 44.1 (MPS) |
| ours fine-tuned, auto mask | 18.95 ± 7.32 | 0.775 | 0.420 | 8.63 | 45.8 (MPS) |
| BOPBtL | 17.29 ± 5.81 | 0.658 | 0.456 | 8.91 | ≈ 2.7 (CPU, offline) |

By `mask_type` (PSNR / LPIPS ↓; 50 images each):

| Method | procedural | NVIDIA |
|---|---|---|
| classical, GT mask | 29.60 / 0.381 | 23.30 / 0.504 |
| ours zero-shot, GT mask | 31.85 / 0.223 | 24.66 / 0.317 |
| ours fine-tuned, GT mask | 33.11 / 0.203 | 25.56 / 0.285 |
| ours zero-shot, auto mask | 23.76 / 0.344 | 13.30 / 0.516 |
| ours fine-tuned, auto mask | 24.21 / 0.338 | 13.70 / 0.502 |
| BOPBtL | 21.75 / 0.367 | 12.83 / 0.544 |

Ours (auto mask) − BOPBtL, paired bootstrap (5,000 resamples, 95% CI): PSNR +1.24 dB
[0.66, 1.97], better on 73/100 images; SSIM +0.073 [0.064, 0.083], 93/100; LPIPS −0.025
[−0.038, −0.013], 66/100. So off the shelf, with neither trained on our data, our
pipeline slightly but significantly beats BOPBtL on every whole-image metric, while
BOPBtL is a little ahead inside the holes. The degradations are our own synthetic ones,
and real damaged prints are untested.

With auto masks, both pipelines leave most damage in place (≈ 10 dB below the GT-mask
row), so **the fair comparison mostly measures scratch detection**. On the first 8
images, BOPBtL's detector (run on a 256 px-short-side copy) found thin procedural
scratches on 3 of 4 images (recall 0.59–0.84, 0 on the fourth) against 0.27–0.34 for our
`detect_scratches`. Neither finds the large NVIDIA holes (recall ≤ 0.19; both score
≈ 13 dB there), since neither was built for blobs. Fine-tuning does not touch
`detect_scratches`, so this bottleneck should survive it. Report this task **per
`mask_type`**.

**Fine-tuned rows.** The inpainting LoRA is the step-0 adapter, identical to pretrained SD
(D11), so `fine-tuned` differs from `zero-shot` **only through the fine-tuned SCUNet**.
With auto masks the denoiser also changes what `detect_scratches` sees, which is why hole
PSNR moves too. Paired bootstrap, 5,000 resamples, 95 % CI:

* **Fine-tuned − zero-shot, GT mask:** PSNR +1.08 dB [0.78, 1.40] (88/100 images), SSIM
  +0.054, LPIPS −0.026 [−0.039, −0.014]. This is close to the +1.46 dB the denoiser gains
  on its own task (D11), so the gain survives the inpainting stage.
* **Fine-tuned − zero-shot, auto mask:** PSNR +0.42 dB [0.29, 0.56], SSIM +0.044, LPIPS
  −0.010 [−0.017, −0.003]. Smaller, because undetected damage dominates the error.
* **Ours fine-tuned (auto mask) − BOPBtL:** PSNR +1.66 dB [1.03, 2.43], better on 82/100;
  SSIM +0.118 [0.104, 0.131], 99/100; LPIPS −0.036 [−0.050, −0.021], 73/100. Hole PSNR
  −0.28 dB [−1.08, 0.57], not significant (zero-shot was −0.51).
* **By mask type.** NVIDIA: ours wins on every metric, hole PSNR included (+0.53 dB
  [0.08, 1.00]). Procedural: ours wins on PSNR, SSIM and LPIPS, but BOPBtL is ahead
  inside the holes on 31/50 images (−1.10 dB [−2.53, 0.60], n.s.), consistent with its
  better thin-scratch detector.

So fine-tuning widened our margin over BOPBtL on every whole-image metric (PSNR +1.24 dB
zero-shot → +1.66 dB, the difference being the fine-tuned SCUNet's +0.42 dB). The margin
is earned outside the holes, by cleaner grain removal on the intact image, not by
detection, which is still BOPBtL's advantage on thin scratches. Both still leave most
damage in place without a GT mask. (See **D16** for the independent Colab L4 GPU replication
and per-image CSVs in `results/eval/`.)

**Handoff.** One person (Sean, on the Mac) runs the whole chain: export, then BOPBtL, then
`evaluate.py`, all with the same `--limit`/`--inpaint-limit` and `--seed`, so the loader's
seed/limit check covers it. Nobody else needs the BOPBtL environment. The results are
copied to `MyDrive/aai521/outputs/`:

* `eval/denoise_inpaint.csv`: the per-image rows notebook 03 reads.
* `bopbtl/outputs/<index:04d>.png` and `bopbtl/manifest.csv`: BOPBtL's restored images,
  for qualitative panels. Image `i` is row `image == i` in the CSV.

Rerun `evaluate.py` and copy the CSV again once the fine-tuned checkpoints exist. BOPBtL
does not need to rerun as long as the seed and limit are unchanged.

## D14 — Host fine-tuned checkpoints on the Hugging Face Hub (2026-12-01)

**Problem.** Fine-tuned weights lived only on the machine that trained them, so the web
app and `evaluate.py` silently fell back to pretrained weights for everyone else, and a
grader cloning the repo could not reproduce the fine-tuned rows. The weights (~1 GB,
mostly DDColor-L's 870 MB) are too large for git.

**Decision.** One public HF model repo for the team (`finetuned.repo_id` in
`configs/models.yaml`) with one folder per training run, mirroring
`$AAI521_DATA_ROOT/checkpoints/<run_name>/`.

* `scripts/upload_checkpoints.py` pushes `best.safetensors` (or `best_lora/` for the SD 1.5
  LoRA), `config.json`, `metrics.csv` and `summary.json` per run, plus a generated model
  card, as one commit. `last_state.pt` (optimiser state, 2.7 GB for DDColor-L) is resume-only
  and never uploaded.
* `scripts/download_models.py` now also fetches those folders into the checkpoint root
  (`--no-finetuned` to skip). The pipeline's existing `<run_name>/best.safetensors` lookup
  is unchanged, so no loader code moved.
* **Swapping a model** (e.g. a better inpainting LoRA): retrain, then
  `upload_checkpoints.py --tasks inpaint -m "..."`. Only that run's files change.
* **Reproducibility.** The upload prints the commit hash; set `finetuned.revision` to it
  before reporting final numbers so later uploads cannot change reported results.

Run folder names come from `configs/train/<task>.yaml` (`config.train_run_names()`), the
same source the pipeline uses. Each set of weights inherits its base model's license
(listed in the model card).

The card declares no `base_model` in its front matter: the Hub reads a list as a merge
and showed a single wrong parent (Swin2SR), while the repo is four independent fine-tunes.
The card's table links each base model instead (`upload_checkpoints.py --card-only`
updates just the card).

## D15 — User testing and the fixes it produced (2026-12-05)

**Problem.** We had no outside testers before the deadline, and the first real-world input
(a phone photo of a family print) crashed the app on Colab with "Unexpected token '<',
"<!doctype "... is not valid JSON".

**Decision.** One team member (Sean) ran a single-rater evaluation: 6 photos (3 LoC
FSA/OWI B&W negatives, 3 family photos), each restored with fine-tuned and with pretrained
weights using the same tasks, mask and prompt, 12 runs rated 1–5 through the in-app form.
The rater knew which weights were used, so the results surface usability problems rather
than measuring user preference. Ratings: `results/user_testing/user_feedback.csv`,
summarized in notebook 04 cell 8.

Shipped fixes (PR #6):

* **Restore errors return JSON** (`@app.errorhandler(InternalServerError)` in
  `src/restoration/webapp/__init__.py`), so the UI shows the real exception. An
  integration test covers it.
* **The Hugging Face cache moved from Drive to Colab local disk** (`/content/hf_cache`) in
  `src/restoration/colab.py`. Drive does not keep the cache's symlinks, so weights resolved
  to 79-byte stubs, which caused the crash.

Findings (overall 2.92 ± 1.08; fine-tuned 3.17 vs. pretrained 2.67 over six paired
photos):

* **Auto-detect is the main failure on real photos.** It flags highlights, eye
  catchlights, teeth and film sprocket holes, and inpainting those distorts faces (the
  group portrait was rated 1 with either weights). Hand-painted masks rated 4–5.
* **Colorization preference is split.** Fine-tuned is muted/warm, pretrained is vivid with
  magenta/red-orange casts. Neither recovers factual color.
* **Inpainting differences between weight sets are not due to the LoRA.** The deployed
  adapter is the zero-initialized step-0 checkpoint (D11), so the fused model equals the
  pretrained one. Differences come from the fine-tuned denoiser changing the input to the
  fixed-seed sampler.
* **"Super-resolve ×4" nets 2× on large inputs**, because `sr_max_input_side` downscales to
  1024 px first.

Not implemented (next steps): a more conservative auto-detect (ignore the frame border,
keep thin linear detections, skip faces, warn on speck-heavy masks) and labeling SR with
its real output size.

## D16 — Full-size Colab GPU evaluation runner, compatibility fixes & Colab L4 replication (2026-12-05)

**Runner separation.** Full-size evaluation (`--limit 200 --inpaint-limit 100 --inpaint-steps 30 --examples 8`,
seed 521) was added as a dedicated Colab GPU runner notebook (`notebooks/colab_evaluate.ipynb`)
so `notebooks/03_evaluation.ipynb` stays strictly a reporting notebook.

**Two result sets.** The outputs saved in `notebooks/03_evaluation.ipynb` are the original
evaluation (the D11 numbers; notebook executed 2026-12-02). The per-image CSVs in
`results/eval/` and the tables below are this Colab L4 replication. The headline conclusions
agree: fine-tuning improves denoising, super-resolution, colorization and the end-to-end
pipeline, inpainting stays at the step-0 LoRA, and our fine-tuned denoise + inpaint beats
BOPBtL on whole-image PSNR and SSIM. Means differ slightly (e.g. fine-tuned SCUNet 35.64 vs
36.04 dB). Likely causes are different hardware and library versions, and the Colab dataset
tar holding 5,721 / 714 / 714 images versus the 5,731 / 716 / 716 split in D9, so the test
images may not be identical. Notebook 03 was deliberately not re-executed: its §5.7
real-damage section depends on data that exists only on the machine that ran it. Cite one
set consistently: notebook 03 for figures and discussion, `results/eval/` for L4 numbers.

**Colab runtime fixes (PyTorch 2.14.1+cu130, Python 3.13, NVIDIA L4 24 GB via VS Code Colab):**

* **`HF_HOME` on local VM SSD (`/content/hf_cache`), not Google Drive FUSE** (`src/restoration/colab.py`,
  confirming D15). `huggingface_hub`'s cache uses POSIX symlinks
  (`snapshots/<rev>/... -> ../../blobs/<sha>`). Google Drive FUSE corrupted/zeroed cached
  snapshots between cells (`deepinv/drunet` logged `124.5 MB` on download and `0.0 MB`
  4 minutes later, triggering `IndexError: pop from empty list` in
  `torch._weights_only_unpickler`). Moving `HF_HOME` to `/content/hf_cache` fixed this;
  downloading all 7 pretrained models (~3.5 GB) takes ~30–35 s on Colab. Fine-tuned checkpoints
  (`MyDrive/aai521/checkpoints/`, plain files via `local_dir`) and evaluation outputs stay on Drive.
* **DRUNet legacy checkpoint loader** (`src/restoration/models/loaders.py`,
  `tests/unit/test_unit_model_loaders.py`). PyTorch 2.6+/2.14 defaults `torch.load` to
  `weights_only=True`, which cannot reliably read DeepInv's legacy pickle DRUNet checkpoint.
  `load_drunet` now loads the trusted snapshot explicitly with `weights_only=False` and
  `strict=True`.
* **BOPBtL headless Matplotlib backend** (`scripts/run_bopbtl_local.sh`). Colab/Jupyter sets
  `MPLBACKEND=module://matplotlib_inline.backend_inline`, which crashed BOPBtL's isolated
  `bopbtl_venv` (`matplotlib-inline` is not installed there). Exporting `MPLBACKEND=Agg` inside
  `run_bopbtl_local.sh` fixed Stage 1 on Colab CPU (`100/100` images in 680 s, ~6 s/image,
  saved to `MyDrive/aai521/outputs/bopbtl/`).
* **`end_to_end` VRAM cleanup** (`scripts/evaluate.py`). Added explicit `del method; free()`
  between `pipeline (zero-shot)` and `pipeline (fine-tuned)` so both 4-model chains are not
  held simultaneously.
* **Dataset staging by Google Drive file ID.** `colab_evaluate.ipynb` stages the 4.64 GiB
  `aai521_dataset.tar` (`5,721 / 714 / 714` train/val/test) directly via authenticated Drive API
  (`MediaIoBaseDownload`) when not already mounted under `MyDrive/aai521/`.

**Full-size Colab L4 evaluation verification** (HF checkpoints rev `cef1c87`, seed 521;
all 6 per-image CSVs committed in `results/eval/*.csv`, and CSVs + 8 qualitative examples/task
+ 100 BOPBtL PNGs bundled in `MyDrive/aai521/outputs/eval_results_bundle.zip`, 163.8 MB):

| Task (n images) | Primary comparison (zero-shot → fine-tuned) | Paired Δ [95% CI] | L4 speed (s/img) |
|---|---|---|---|
| Denoise (200) | SCUNet PSNR 34.59 → **36.04 dB** (SSIM 0.902 → 0.917, LPIPS 0.181 → 0.169) | +1.45 [+1.27, +1.65] dB | 0.063 |
| Super-res ×4 (200) | Swin2SR PSNR 32.30 → **34.52 dB** (SSIM 0.867 → 0.889, LPIPS 0.264 → 0.220) | +2.22 [+1.96, +2.49] dB | 0.067 |
| Colorize (200) | DDColor-L LPIPS 0.176 → **0.065** (CIEDE2000 12.59 → 6.30, PSNR 22.49 → 29.14) | −0.111 [−0.118, −0.104] | 0.167 |
| Inpaint (100) | SD 1.5 LPIPS 0.079 → 0.079 (step-0 LoRA kept; Big-LaMa 0.039, Telea 0.077) | 0.000 [0.000, 0.000] | 1.49 |
| End-to-end (100) | Pipeline PSNR 15.49 → **18.60 dB** (LPIPS 0.625 → 0.485; classical 17.73 / 0.717) | +3.11 [+2.71, +3.52] dB | 1.97 |

**Colab L4 `denoise_inpaint` vs BOPBtL results** (100 test images, seed 521, Colab L4;
2,000-resample paired bootstrap 95% CIs from `results/eval/denoise_inpaint.csv`):

| Method | PSNR (dB) | SSIM | LPIPS ↓ | Hole PSNR (dB) | s/img (L4) |
|---|---:|---:|---:|---:|---:|
| classical (NLM → Telea), GT mask | 26.63 ± 5.06 | 0.7128 | 0.4509 | 22.20 | 0.44 |
| ours zero-shot (GT mask) | 28.34 ± 6.07 | 0.7942 | 0.2816 | 21.84 | 1.59 |
| **ours fine-tuned (GT mask)** | **29.68 ± 6.53** | **0.8460** | **0.2485** | **22.52** | 1.59 |
| ours zero-shot (auto mask) | 18.48 ± 6.83 | 0.7390 | 0.4425 | 8.23 | 1.55 |
| **ours fine-tuned (auto mask)** | **18.81 ± 6.94** | **0.7806** | **0.4322** | **8.25** | 1.63 |
| BOPBtL (Wan et al., 2020) | 17.07 ± 5.63 | 0.6542 | 0.4715 | 8.63 | ~6.0 (Colab CPU, offline) |

* **Fine-tuning effect on `denoise_inpaint`:** With GT masks, fine-tuning significantly improves
  every metric over zero-shot (PSNR **+1.34 dB** `[+1.03, +1.67]`, SSIM **+0.0518**
  `[+0.0390, +0.0643]`, LPIPS **−0.0331** `[−0.0459, −0.0208]`, hole PSNR **+0.68 dB**
  `[+0.35, +1.01]`). With auto masks, fine-tuning also improves all whole-image metrics
  (PSNR **+0.33 dB** `[+0.20, +0.46]`, SSIM **+0.0416** `[+0.0308, +0.0521]`, LPIPS
  **−0.0102** `[−0.0165, −0.0037]`) while hole PSNR is unchanged (`+0.02 dB` `[−0.20, +0.20]`),
  confirming D13's finding that `detect_scratches` recall — not denoising — bottlenecks
  auto-mask hole recovery.
* **Fine-tuned ours (auto mask) vs BOPBtL:** Fine-tuning widens our lead over BOPBtL across
  all whole-image metrics: **PSNR +1.73 dB** `[+1.12, +2.40]`, **SSIM +0.1264**
  `[+0.1118, +0.1410]`, **LPIPS −0.0392** `[−0.0543, −0.0228]`. Inside-hole PSNR difference
  (`−0.39 dB` `[−1.13, +0.41]`) is not statistically distinguishable from zero.

## D17 — Public Colab GPU web-app deployment & external pilot user testing (2026-12-05)

**Deployment.** `notebooks/04_web_app.ipynb` runs the Flask web app (`restoration.webapp`) on
a Colab Pro L4 GPU directly from VS Code's Google Colab extension (with no local CUDA GPU
required). Key deployment updates:

* Detect Colab via `importlib.util.find_spec("google.colab") is not None` (reliable in both
  VS Code Colab and Colab Web), force `HF_HOME=/content/hf_cache` (D15/D16), and pass
  `require_dataset=False` so inference uses only HF pretrained + fine-tuned checkpoints.
* Expose port 5000 publicly via **Cloudflare Quick Tunnel** (`cloudflared`, `SHARE_PUBLIC = True`),
  redirecting `cloudflared` output to `/tmp/cloudflared.log` rather than an unread `PIPE` so
  long user-testing sessions do not block.
* Persist ratings directly to `MyDrive/aai521/outputs/user_feedback.csv` via
  `$AAI521_FEEDBACK_PATH` so tester submissions survive Colab disconnects.

**External pilot user-testing results** (7 submissions recorded in `results/user_feedback.csv` on
2026-12-05 via the public tunnel, 1–5 Likert scale; complements Sean's paired evaluation in D15;
note rows 6–7 have identical ratings/comments 1 s apart, indicating a likely double-click
submission):

| Metric | Responses (`n`) | Mean | Std |
|---|---:|---:|---:|
| Overall | 7 | **3.86** | 0.90 |
| Denoise | 6 | **4.50** | 0.55 |
| Super-resolution | 3 | **3.00** | 0.00 |
| Colorize | 5 | **2.60** | 1.52 |
| Inpaint | 3 | **2.00** | 0.00 |

* **Qualitative alignment with quantitative metrics and D15:**
  * **Denoising (4.50/5)** was the highest-rated stage, consistent with fine-tuned SCUNet's
    strong test-set PSNR/SSIM gains (D11/D16).
  * **Colorization (2.60/5, high variance)** drew split reactions: strong on clean B&W photos,
    but testers reported washed-out/bleached tones or minimal color added on some images,
    echoing the faded-archival-target trade-off identified in D6/D9/D15.
  * **Super-resolution (3.00/5)** produced high visual quality, though one tester noted the
    output did not appear 4× larger — echoing D15 (`PipelineConfig.sr_max_input_side = 1024`
    caps pre-upscale input size and the UI comparison slider renders before/after at equal width).
  * **Inpainting (2.00/5)** was rated lowest, with feedback that SD 1.5 hallucinated minor
    artifacts where the main subject was sitting — matching D11's negative LoRA result and
    D13/D15's auto-mask finding.
  * **UX observations:** Cold-start latency on the first request was noticed ("took a long time
    to see results") while warm requests were "quick", and rapid double-clicking logged a
    duplicate feedback row 1 s apart — motivating button-disable debouncing and a model-loading
    status indicator as next UI steps.
