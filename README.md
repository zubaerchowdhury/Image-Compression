# Image-Compression

A JPEG-like image codec written from first principles in Python, built as the CSC459 final project.

The goal is to make the image files that the [Lazarus Project](https://lazarusprojectimaging.com/) imaging lab works with take far less storage: the uncompressed `.tif` scans from its 50-megapixel MegaVision camera (about 150 MB each) and the uncompressed `.bmp` frames from its probe camera (about 4 MB each). Ordinary `.jpg` photos are accepted as well.

Nothing in the compression path calls an image-codec library. The colour conversion, chroma subsampling, 8×8 DCT, quantisation, zig-zag and run-length coding, Huffman coding, bit packing and the JPEG, TIFF and BMP file writers are all implemented in this repository with NumPy and the Python standard library.

```
RGB image -> YCbCr -> 4:2:0 chroma subsampling -> 8x8 blocks -> DCT -> quantisation (lossy) -> Huffman coding -> file
```

The output keeps the **same file type** as the input and is written to the `output` folder.

| File | What it is |
|---|---|
| `img-comp-algo.py` | The whole codec as one script, runnable from a terminal |
| `img-comp-algo.ipynb` | The same code as a notebook, one pipeline stage per section, with explanations, figures and saved outputs |
| `Assets/` | 13 test images (6 TIFF, 5 BMP, 2 JPEG), stored with Git LFS |
| `requirements.txt` | The Python packages the project needs |

## 1. Get the code and the test images

The test images are about 1.4 GB and are stored with **Git LFS**. Install Git LFS once, before cloning:

| System | Install Git LFS |
|---|---|
| macOS | `brew install git-lfs` |
| Windows | Included with [Git for Windows](https://git-scm.com/download/win); otherwise `winget install GitHub.GitLFS` |
| Linux | `sudo apt install git-lfs` (or your distribution's package) |

Then:

```bash
git lfs install
git clone https://github.com/zubaerchowdhury/Image-Compression.git
cd Image-Compression
```

With Git LFS installed, `git clone` downloads every image by itself.

**If the images did not download.** Without Git LFS, or with GitHub's *Download ZIP* button, each file in `Assets` is only a three-line text placeholder. Run this inside the project folder to replace the placeholders with the real images:

```bash
git lfs install
git lfs pull
```

`git lfs ls-files` lists every image; a `*` after the hash means the real file is there, a `-` means it is still a placeholder.

The program checks this too. Given a placeholder, it downloads that one image with `git lfs pull` by itself. If it cannot (Git LFS is not installed, or the folder is a ZIP download), it stops and prints the steps above instead of failing with a decoding error.

## 2. Install

You need Python 3.10 or newer (tested with Python 3.14).

macOS / Linux:

```bash
python3 -m venv img-comp-algo
source img-comp-algo/bin/activate
python -m pip install -r requirements.txt
```

Windows (PowerShell):

```powershell
py -m venv img-comp-algo
img-comp-algo\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

In the Windows Command Prompt, activate with `img-comp-algo\Scripts\activate.bat` instead.

A separate environment is optional. The notebook's first code cell checks the Python it is running in and, if a needed package is missing, installs `requirements.txt` into that environment.

## 3. Run

### The script

```bash
python img-comp-algo.py                                # the settings at the top of the file (Assets/alo_visible.bmp, quality 50)
python img-comp-algo.py Assets/alo_UV.bmp              # one file
python img-comp-algo.py Assets --quality 30            # every image in a folder
python img-comp-algo.py Assets/Metrum-1b_RGB.tiff --mode 8bit-quant
python img-comp-algo.py --help                         # all options
```

| Option | Meaning | Default |
|---|---|---|
| `path` | An image file, or a folder of images | `Assets/alo_visible.bmp` |
| `--mode` | `compress` (the JPEG-like pipeline) or `8bit-quant` (16-bit or float TIFF to 8-bit TIFF) | `compress` |
| `--quality` | 1 (smallest file) to 100 (best quality) | `50` |
| `--out` | The folder that receives the results | `output` |
| `--stretch` | `8bit-quant` only: stretch the 0.1 to 99.9 percentile range to 0..255 | off |
| `--no-verify` | Skip the decode check and the PNG preview | off |

### The notebook

Open `img-comp-algo.ipynb` in Jupyter (`jupyter notebook img-comp-algo.ipynb`) or in VS Code, choose a **Python 3** kernel, and run all cells. The settings (image path, mode, quality) are in section 2. The notebook is saved with its outputs, so it can also be read on GitHub without running anything.

### Paths on macOS and Windows

The path settings are written to work on both systems. A relative path such as `Assets/alo_UV.bmp` starts at the project folder, wherever that is. Forward slashes and back slashes are both accepted, and so are the quotes that Windows adds with *Copy as path*. In the Python source, write a full Windows path as a raw string: `r"C:\Users\me\Pictures\scan.tif"`.

## 4. What you get

Every result goes to the `output` folder next to the code, and the notebook also shows it in the cell output. A result with the same name from an earlier run is **overwritten**, not duplicated.

| Input | Result in `output/` | Opens in ordinary image viewers? |
|---|---|---|
| `name.jpg`, `name.jpeg` | `name_q50.jpg`: a baseline JPEG | Yes |
| `name.tif`, `name.tiff` | `name_q50.tif`: a TIFF whose pixel data is one JPEG-compressed strip (TIFF compression 7) | Yes (checked with Pillow and with the built-in image reader of macOS, which Preview and Quick Look use) |
| `name.bmp` | `name_q50.bmp`: a BMP whose pixel data is a JPEG stream (`BI_JPEG`) | **No, see below** |
| any of them | `name_q50_<type>_decoded.png`: a lossless picture of the decoded result | Yes |

`q50` is the quality setting. The `8bit-quant` mode writes `name_8bit.tif`.

**The compressed `.bmp` opens only in this program.** A normal 24-bit BMP stores raw pixels, so it cannot be made much smaller and stay a normal BMP. The BMP format does define a variant that holds JPEG data (`BI_JPEG`), and that is what this program writes. Microsoft defined that variant for sending JPEG data to printers, and ordinary image viewers and libraries do not implement it: Pillow and the built-in image reader of macOS both refuse the file. This is expected and does not mean the file is damaged. `exiftool` reports it as a BMP with JPEG compression, and without its 54-byte header it is an ordinary JPEG. To look at it, use any of these:

* the notebook, which reads the `.bmp` back from the `output` folder and displays it (section 18);
* the PNG preview saved beside it (`name_q50_bmp_decoded.png`), which opens anywhere;
* this program itself: it accepts its own `.bmp` and `.tif` results as input.

Phone photos are stored sideways with an EXIF tag that tells viewers to rotate them. The program applies that rotation to the pixels, so the result is upright. Other metadata (EXIF, colour profile) is not copied to the result.

## 5. Results

All 13 test images at the default quality 50, measured on an Apple-silicon Mac:

| Image | Pixels | Input | Output | Smaller by | Bits per pixel | PSNR |
|---|---|---|---|---|---|---|
| `Calix_1r_00_RGB.tif` | 6132 × 8176 | 150.43 MB | 2.65 MB | 56.7× | 0.42 | 35.17 dB |
| `Calix_1r_10_RGB.tif` | 6132 × 8176 | 150.43 MB | 2.68 MB | 56.2× | 0.43 | 34.87 dB |
| `Macbeth_RathPacInngel_RGB.tif` | 6132 × 8176 | 150.44 MB | 0.60 MB | 250.5× | 0.10 | 44.90 dB |
| `Macbeth_Ver2026_Day2on_RGB.tif` | 6132 × 8176 | 150.44 MB | 0.80 MB | 188.1× | 0.13 | 44.15 dB |
| `NZ_frag_RGB_TC.tiff` | 8176 × 6132 | 150.43 MB | 1.38 MB | 108.8× | 0.22 | 38.79 dB |
| `Metrum-1b_RGB.tiff` (32-bit float) | 8176 × 6132 | 601.66 MB | 1.44 MB | 418.5× | 0.23 | 39.15 dB |
| `alo_IR.bmp` | 1280 × 1024 | 3.93 MB | 0.027 MB | 145.8× | 0.16 | 39.04 dB |
| `alo_UV.bmp` | 1280 × 1024 | 3.93 MB | 0.058 MB | 67.5× | 0.36 | 34.76 dB |
| `alo_visible.bmp` | 1280 × 1024 | 3.93 MB | 0.073 MB | 53.7× | 0.45 | 34.25 dB |
| `ucf_UV.bmp` | 1280 × 1024 | 3.93 MB | 0.064 MB | 61.3× | 0.39 | 34.06 dB |
| `ucf_visible.bmp` | 1280 × 1024 | 3.93 MB | 0.062 MB | 63.5× | 0.38 | 34.21 dB |
| `Codex_list_visible.jpeg` | 3024 × 4032 | 3.13 MB | 0.71 MB | 4.4× | 0.47 | 35.54 dB |
| `Codex_text_visible.JPEG` | 3024 × 4032 | 3.03 MB | 0.59 MB | 5.1× | 0.39 | 35.44 dB |
| **All 13 images** | | **1379.7 MB** | **11.1 MB** | **123.9×** | | |

How to read the table:

* *Bits per pixel* is the size of the output file in bits divided by `width × height`. An uncompressed RGB image has 24.
* *Smaller by* compares file sizes on disk. The TIFF and BMP inputs are uncompressed. The two photos were already JPEGs, so they shrink much less. The float TIFF stores 32 bits per sample and is reduced to 8 bits before compression, which is why its ratio is the largest.
* *PSNR* compares the decoded result with the 8-bit input; higher means closer to the input. For the two photos the input is itself a lossy JPEG.
* A 50-megapixel scan takes 3 to 5 seconds to compress, 6 to 26 seconds for the optional decode check, and about 4.5 GB of memory.
* Your byte counts can differ from the table by a few bytes, because the DCT is computed in floating point and NumPy builds round differently: two builds gave 73,161 and 73,139 bytes for `alo_visible.bmp`, with the same PSNR to four decimal places.

### The quantisation tables

The codec builds its own quantisation tables (the step grows with the distance from the DC corner: `8 + 6(u + v)` for luma, `16 + 12(u + v)` for chroma) instead of using the example tables from Annex K of the JPEG standard, which most encoders use. With the standard tables swapped in, and comparing at **equal file size** on the 13 test images, the project's tables gave the higher PSNR in 42 of 47 comparisons, by 0.23 dB on average (from −0.07 to +0.89 dB).

That is a statement about PSNR only. The standard tables were tuned for what the eye notices, and PSNR does not measure that, so a higher PSNR does not mean the picture looks better. Section 24 of the notebook shows the rate–distortion curves for both table sets and a zoomed side-by-side at low quality and equal file size, so you can judge for yourself.

## 6. Limits

* Baseline JPEG only: 8 bits per sample, Huffman coding, 4:2:0 chroma subsampling for colour images. 16-bit and float TIFFs are reduced to 8 bits first.
* At most 65,535 pixels per side (a limit of the JPEG format).
* The compressed `.bmp` is not readable by other software (section 4).
* The decoder is written for clarity, not speed.
