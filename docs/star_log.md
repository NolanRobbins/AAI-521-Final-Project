# Running log: challenges and what we tried (feeds the report's STAR narrative)

## 2026-12-01

- **Fine-tuned weights only existed on the training machine.** The web app and evaluate.py
  silently fell back to pretrained weights elsewhere. *Action:* hosted the four runs on a
  team HF repo pinned to a commit (D14, PR #4). *Result:* a fresh `download_models.py
  --models --finetuned` pulled 996 MB, SHA-256 matched the trainer's files, and the
  pipeline loaded all four tasks as fine-tuned.
- **Rerunning the BOPBtL comparison would redo 2.4 h of zero-shot SD rows.** *Action:* added
  `evaluate.py --methods` to run a subset of methods and merge them into the existing CSV.
  Backed up the zero-shot CSV first (`denoise_inpaint.zeroshot_backup.csv`).
- **"Fine-tuned" BOPBtL rows are not fully fine-tuned.** The inpaint LoRA is the step-0
  adapter (D11), so fine-tuned vs zero-shot on this task isolates the fine-tuned SCUNet.
  Documented in notebook 03 §5.6.
- **Sandbox git mishap.** Left a duplicate stash and a stray lock file. Verified the stash
  equalled the working-tree diff before dropping it.
- **Phantom mypy errors** (unused `type: ignore`, missing `restoration.evaluation`
  attributes) came from a stale incremental `.mypy_cache`, not from the code. `mypy
  --no-incremental` was clean. Fix: delete `.mypy_cache`.
- **RealOld (Pik-Fix) access never arrived.** *Action:* §5.7 made it optional and added a
  fallback: no-reference IQA (NIQE, BRISQUE, MUSIQ) on hand-picked LoC FSA/OWI B&W
  negatives, with the caveat that no-ref IQA can reward hallucinated detail.
- **pyiqa dependency clash.** pyiqa pulls `opencv-python`, which collides with our
  `opencv-python-headless` (both own `cv2/`). Installed it with `--no-deps` plus its other
  deps. Kept it out of requirements.txt; the notebook imports it only for §5.7.
- **Choosing real-damage photos.** Ranking the 299-image B&W pool with `detect_scratches`
  mostly surfaced film borders and dense texture, not scratches (the same detector weakness
  D13 found). The picks are provisional and need a human pass.
- **"Multiple runs" without retraining.** Retrains would take 4–8 h each on MPS. Chosen
  instead: (A) repeat the only stochastic stage, SD sampling, with `evaluate.py
  --sample-seed k` (seed = index + 1000·k); (B) repeat denoise + colorize under new
  degradation seeds. Snag: SD's `torch.Generator` lives on the device, so CUDA and MPS
  draw different noise for the same seed. Nolan's CUDA rows can't serve as one of the
  Mac's runs without mixing hardware variance into the std.
- **Fine-tuned BOPBtL rows done (12:06).** The merge left the zero-shot rows byte-identical.
  Ours fine-tuned (auto mask) vs BOPBtL: PSNR +1.66 dB [1.03, 2.43], SSIM +0.118, LPIPS
  −0.036, hole PSNR tied. Fine-tuned SCUNet alone: +0.42 dB (auto) / +1.08 dB (GT mask).
  Takeaway for the report: detection is the bottleneck (≈ 10 dB gap to GT masks).
- **Repeated runs done (12:10–14:05).** Denoise over 3 degradation seeds: fine-tuned gain
  +1.36 ± 0.10 dB (matches D11's +1.46 on CUDA). SD over 2 sampling seeds: LPIPS
  0.0787 ± 0.0011. *Surprise:* the colorize repeats were identical (std = 0) because its
  input is the luminance of a fixed crop and no seed touches it. That's ~13 min of compute
  that couldn't measure anything; we should have checked what the seed controls first.
- **No-ref IQA preferred the wrong model.** On the real negatives, MUSIQ scored zero-shot
  56 vs fine-tuned 37. Looking at the images, zero-shot paints vivid but wrong colour
  (magenta clothes, a purple barn) and fine-tuned is muted sepia. That's a concrete case of
  no-ref IQA rewarding hallucination, worth a figure in the report.

## 2026-12-02

- **Third SD sampling run.** Two runs gave a std from a single difference, and denoise
  already had three seeds, so we ran `--sample-seed 3` (~36 min) for a consistent "mean ±
  std over 3 runs". SD over 3 runs: LPIPS 0.0780 ± 0.0014, PSNR 32.19 ± 0.07, hole PSNR
  21.58 ± 0.08. The conclusions didn't change.
