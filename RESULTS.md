<!-- DRAFT 2026-08-04 — for Daniel's voice pass before the repo goes public. Numbers regenerate
deterministically from cached raw output (frozen norm 2026-11-30a, scorer 3.0, postproc 3). -->

# Results — what the board shows

The findings walkthrough for the current leaderboard. [GLOSSARY.md](GLOSSARY.md) explains how to
read each number; [DESIGN.md](DESIGN.md) explains why the numbers are built this way.

## One board

**2,165 pages, 32 models.** Every page of the IMPACT-BHL ground truth
(via [`finebooks/bhl-impact-gt`](https://huggingface.co/datasets/finebooks/bhl-impact-gt)),
including 428 sparse/blank pages (plates, blanks, near-empty pages), scored for every model on the
board. We ran 34 models; two are held back — see *What counts as a score*, below.

**A page can end three ways.** Scored; *looped* — the model hit its token cap mid repetition loop,
which is counted in the Loop % column, scored as a page with no output in CER all pages, and
excluded from that row's other aggregates; or
*errored* — the producer failed, and a single producer error makes the row ineligible for ranking
(fail-closed). Every row below has zero producer errors.

## Headline results (full 2,165 pages · scored 2026-08-04; four rows added 2026-10-23, one 2026-10-25, two 2026-10-26, one 2026-10-27, one 2026-10-28, one 2026-10-30, one 2026-11-23; all rows re-scored 2026-11-30 under norm 2026-11-30a; one row added 2026-12-01, one 2026-12-03, three 2026-12-15)

| Rank | Model | CER all pages | 95% CI | CER reading | 95% CI | Content CER | Sparse/blank CER | Recall | Loop % |
|---:|---|---:|---|---:|---|---:|---:|---:|---:|
| 1 | datalab-to/chandra-ocr-2 | 0.0213 | [0.0151, 0.0278] | 0.0213 | [0.0151, 0.0278] | 0.0184 | 3.14 | 0.9810 | 0.09 |
| 2 | PaddlePaddle/PaddleOCR-VL-1.8 | 0.0236 | [0.0153, 0.0293] | 0.0236 | [0.0153, 0.0293] | 0.0200 | 3.78 | 0.9736 | 0.00 |
| 3 | ibm-granite/granite-docling-v2-2b | 0.0302 | [0.0173, 0.0396] | 0.0302 | [0.0173, 0.0396] | 0.0283 | 2.03 | 0.9605 | 0.00 |
| 4 | lightonai/LightOnOCR-3-4B | 0.0307 | [0.0225, 0.0389] | 0.0246 | [0.0184, 0.0303] | 0.0225 | 2.28 | 0.9711 | 0.42 |
| 5 | ATH-MaaS/OvisOCR2 | 0.0325 | [0.0246, 0.0390] | 0.0300 | [0.0232, 0.0356] | 0.0275 | 2.79 | 0.9614 | 2.54 |
| 6 | baidu/Unlimited-OCR-2 | 0.0328 | [0.0258, 0.0415] | 0.0328 | [0.0258, 0.0415] | 0.0310 | 1.90 | 0.9675 | 0.14 |
| 7 | rednote-hilab/dots.mocr | 0.0329 | [0.0137, 0.0532] | 0.0210 | [0.0136, 0.0281] | 0.0188 | 2.23 | 0.9837 | 0.88 |
| 8 | openbmb/MiniCPM-OCR-1.0 | 0.0333 | [0.0151, 0.0468] | 0.0333 | [0.0151, 0.0468] | 0.0312 | 2.29 | 0.9634 | 0.00 |
| 9 | tiiuae/Falcon-OCR@v1.5 | 0.0335 | [0.0254, 0.0425] | 0.0301 | [0.0241, 0.0365] | 0.0281 | 2.31 | 0.9713 | 0.88 |
| 10 | kraken/PP-OCRv6-medium | 0.0338 | [0.0238, 0.0442] | 0.0338 | [0.0238, 0.0442] | 0.0316 | 2.34 | 0.9763 | 0.00 |
| 11 | datalab-to/surya-ocr-2.5 | 0.0350 | [0.0299, 0.0412] | 0.0350 | [0.0299, 0.0412] | 0.0326 | 2.62 | 0.9672 | 0.00 |
| 12 | allenai/olmOCR-2-7B-1025-FP8 | 0.0370 | [0.0128, 0.0543] | 0.0278 | [0.0121, 0.0439] | 0.0259 | 1.96 | 0.9573 | 0.55 |
| 13 | ATH-MaaS/OvisOCR3 | 0.0377 | [0.0291, 0.0467] | 0.0373 | [0.0280, 0.0466] | 0.0275 | 10.38 | 0.9650 | 0.46 |
| 14 | lightonai/LightOnOCR-3-0.8B | 0.0437 | [0.0343, 0.0514] | 0.0364 | [0.0259, 0.0463] | 0.0337 | 2.80 | 0.9660 | 0.88 |
| 15 | **llamaindex/OCRia-nano-1** (new) | 0.0462 | [0.0285, 0.0598] | 0.0462 | [0.0285, 0.0598] | 0.0441 | 2.27 | 0.9335 | 0.00 |
| 16 | PaddlePaddle/PaddleOCR-VL-1.6 | 0.0476 | [0.0332, 0.0606] | 0.0392 | [0.0258, 0.0499] | 0.0366 | 2.69 | 0.9415 | 6.47 |
| 17 | rednote-hilab/dots.ocr | 0.0483 | [0.0265, 0.0762] | 0.0223 | [0.0155, 0.0294] | 0.0207 | 1.79 | 0.9704 | 3.88 |
| 18 | **datalab-to/indra-ocr@v1.2.0** (new) | 0.0513 | [0.0248, 0.0732] | 0.0513 | [0.0248, 0.0732] | 0.0492 | 2.27 | 0.9554 | 0.00 |
| 19 | zai-org/GLM-OCR | 0.0527 | [0.0284, 0.0733] | 0.0491 | [0.0256, 0.0720] | 0.0235 | 26.93 | 0.9674 | 0.51 |
| 20 | **datalab-to/indra-ocr@tiny-v1** (new) | 0.0537 | [0.0277, 0.0725] | 0.0537 | [0.0277, 0.0725] | 0.0515 | 2.35 | 0.9387 | 0.00 |
| 21 | lightonai/LightOnOCR-2-1B | 0.0556 | [0.0350, 0.0854] | 0.0407 | [0.0247, 0.0569] | 0.0270 | 15.79 | 0.9688 | 2.08 |
| 22 | baidu/Unlimited-OCR | 0.0575 | [0.0327, 0.0772] | 0.0575 | [0.0327, 0.0772] | 0.0422 | 16.19 | 0.9537 | 0.46 |
| 23 | nvidia/Nemotron-3.5-Parse | 0.0584 | [0.0485, 0.0682] | 0.0577 | [0.0478, 0.0676] | 0.0446 | 13.88 | 0.9202 | 6.56 |
| 24 | datalab-to/indra-ocr | 0.0620 | [0.0256, 0.0989] | 0.0620 | [0.0256, 0.0989] | 0.0599 | 2.30 | 0.9493 | 0.00 |
| 25 | tesseract-5 | 0.0642 | [0.0421, 0.0794] | 0.0642 | [0.0421, 0.0794] | 0.0590 | 5.51 | 0.9210 | 0.00 |
| 26 | deepseek-ai/DeepSeek-OCR-2 | 0.0663 | [0.0450, 0.0951] | 0.0613 | [0.0449, 0.0832] | 0.0594 | 2.09 | 0.9262 | 0.32 |
| 27 | baidu/Qianfan-OCR | 0.0669 | [0.0397, 0.0937] | 0.0574 | [0.0311, 0.0876] | 0.0403 | 17.89 | 0.9540 | 1.06 |
| 28 | deepseek-ai/DeepSeek-OCR | 0.0676 | [0.0471, 0.0840] | 0.0615 | [0.0466, 0.0751] | 0.0588 | 2.96 | 0.9206 | 0.55 |
| 29 | Qwen/Qwen3.5-9B | 0.0704 | [0.0402, 0.0949] | 0.0499 | [0.0287, 0.0759] | 0.0306 | 19.98 | 0.9587 | 1.52 |
| 30 | SoMarkAI/OXR-1.0 | 0.1104 | [0.0330, 0.1762] | 0.1104 | [0.0330, 0.1762] | 0.1085 | 2.11 | 0.9551 | 0.00 |
| 31 | ds4sd/SmolDocling-256M-preview | 0.1252 | [0.0690, 0.1719] | 0.0661 | [0.0342, 0.1007] | 0.0649 | 1.21 | 0.8892 | 5.22 |
| 32 | tiiuae/Falcon-OCR | 0.1383 | [0.0891, 0.1835] | 0.1383 | [0.0891, 0.1835] | 0.1123 | 27.66 | 0.9564 | 0.00 |

The board is ranked on CER all pages: the reading-lane CER over all 2,165 pages, where a looped page
is scored as if the model returned nothing (its whole reference text is missed, and none of the
runaway text is charged). CER reading and the columns to its right, Loop % excepted, are computed on the pages the row
finished; for a row that never loops the two CERs are equal. [DESIGN.md](DESIGN.md) explains the
choice.

Where 95% CIs overlap, the order is not established — chandra-ocr-2 leads on the point estimate, but its
interval overlaps every row from 2nd to 10th, and most mid-table neighbours overlap. Loop % carries
a selection bias in CER reading: looped pages are excluded from that row's other numbers, so a
high loop rate can mean the row is scored with its hardest pages removed, when the loops fall on
content pages (dots.ocr is scored on 96.1%
of the corpus, PaddleOCR-VL-1.6 on 93.5%, DeepSeek-OCR-2 on 99.7%). CER all pages charges those
pages as missed text, but a loop on a page with no reference text costs nothing there.
Read Loop % alongside CER, never on its own.

## Reading this board

- **CIs first, ranks second.** Where the 95% CIs overlap — the top ten do, and most mid-table
  neighbours do — the order is not established.
- **Loop %** is the repetition-loop rate, the characteristic neural failure on this material
  (Tesseract's is 0.00). Looped pages are excluded from that row's other numbers except CER all
  pages, so a high rate can also mean CER reading is scored with the row's hardest pages removed; and
  a loop on a page with no reference text costs nothing in CER all pages — read it alongside CER,
  never alone.
- **Sparse CER** is where models diverge most: strong content OCR can coexist with runaway
  hallucination on near-empty pages (compare GLM-OCR's 0.0235 content vs 26.93 sparse). If your
  collection has plates and blanks — most real collections do — weight this column.
- **The two CER lanes** separate formatting from misreading: *reading* folds long-s, case and
  ligatures; *diplomatic* keeps them. A wide gap (LightOnOCR-2: 0.0864 dip / 0.0407 read) means
  normalization choices, not reading errors.
- **Reads is a policy, not a quality**: whether a model transcribes page furniture (running heads,
  page numbers). Body-only CER compares against body GT, so verbatim models pay a small insertion
  cost for furniture (while Over-x scores against full text so faithful furniture is not charged as
  junk) — and if you need furniture preserved, this column matters as much as CER.
- **Params are measured**, from each repo's safetensors index, not model names: GLM-OCR "0.9B" is
  1.33B; olmOCR-2-"7B" is 8.29B.

What the run *found* — specialists vs the generalist, what triggers repetition loops, how serving
configuration moved one model from the bottom of the board to the top — is written up in the
accompanying blog post rather than here.

## The line recogniser

`kraken/PP-OCRv6-medium` is the first row that is not a single end-to-end model: kraken's bundled
`blla` segmenter finds the text lines and orders them, then a 15.9M-parameter CTC recogniser
transcribes each one. It ranks 10th on the headline (4th when it was added in September), with a
confidence interval overlapping most of the top ten. Three things about it are worth more than the rank.

**It wins the diplomatic lane outright.** CER diplomatic 0.0405, against 0.0503 for the next best
(dots.mocr) and 0.0560 for dots.ocr. The two lanes differ in whether
long-s, ligatures and case are folded before scoring, so diplomatic divided by reading measures
how much of a model's reading-lane score depends on that folding. kraken's is 1.20x (0.0405/0.0338);
dots.ocr's is 2.51x (0.0560/0.0223) — more than half of its reading-lane score is the fold. The
generative models partly win the reading lane by modernising orthography as they read, and on a
board about historical print the diplomatic column is the one that says who transcribed the page
in front of them.

**It is scored on every page.** n = 2,165, loop rate 0.00 — a CTC recogniser has no token cap to
run into. On CER reading, rows that loop are scored with their looped pages (disproportionately
the hard ones) excluded from their own aggregates: dots.ocr, 3rd on that column, is scored on
96.1% of the corpus. The headline counts those pages as missed text, so there the comparison with
kraken is like-for-like, except for loops on pages with no reference text.

**Its weakness is segmentation, not recognition.** Two failures show up, and neither is visible in
the error or loop columns:

- *Dropped decorated initials.* 90 lines across 77 pages (3.6% of pages) begin exactly one capital
  short - "HIS is so rare" for THIS, "EEBOHM observe" for SEEBOHM, "ESPECTING the" for RESPECTING.
  The drop capital is its own region, and the line that reaches the recogniser starts after it.
- *Captions.* Global token evidence 0.53, against 0.84 for dots.ocr - the one region type where
  kraken is clearly beaten. It leads on body text, footnotes, section headers and both page
  furniture types (page headers 0.95 vs dots.ocr's 0.29).

Separately, 36 lines across the whole corpus were lost to polygonisation failures - kraken drops a
line it cannot turn into a polygon rather than failing the page. That is 0.05% of lines, but it is
silent: it appears only as a warning in the job log, never in the output, so it is recorded here
rather than inferred from the scores. See the driver docstring for how to measure it.

A note on throughput, which this board deliberately does not score. The model card claims the
family offers VLM-level accuracy "with vastly higher throughput". The recogniser is indeed fast -
0.039 s per line on an A10G. The pipeline is not: 12.3 s per page against 3-5 s for most
specialists on identical hardware, because ~90% of the time is CPU-side segmentation (a five-scale
ridge filter over an upsampled heatmap, which runs even on blank pages) and the run was serial per
page while the VLM rows had a concurrency window. The recogniser's claim survives; the pipeline's
does not, as deployed by default.

## The Qwen decoding ablation

Qwen3.5-9B is the only board model whose card recommends sampling (T=0.7, top_p 0.8,
presence_penalty 1.5). Every OCR specialist runs greedy. Three complete 2,165-page variants:

| Variant | Config | CER reading | Loop % |
|---|---|---:|---:|
| greedy, no penalties | T=0.0 | 0.0440 | 2.31 |
| **greedy + card penalties** *(board row)* | T=0.0, presence 1.5 | 0.0507 | 1.52 |
| full card sampling | T=0.7, top_p 0.8, presence 1.5 | 0.0533 | 0.79 |

The board row keeps greedy decoding (comparable with every other row) while restoring the card's
presence penalty — plain greedy would silently strip an anti-repetition guard the card specifies.
Note how the three variants order: the *lowest* CER belongs to the variant that loops most, because
looped pages are excluded and they are disproportionately hard pages — the Loop % selection bias,
visible inside a single model. On any of the three variants, Qwen3.5-9B trails the leading
specialists on this corpus.

## Four rows added in October 2026

Run 2026-10-23 on the same pinned benchmark revision, norm, scorer and post-processing version as
the rest of the board, so the numbers are directly comparable. Combining all twenty scorecards
reproduces every existing row's numbers exactly. Provenance for each row is in
`data/full-2026-08/provenance/` (`chandra-ocr2`, `lighton-ocr3-4b`, `lighton-ocr3-0.8b`, `indra-ocr`).

**datalab-to/chandra-ocr-2 (3rd when added, 1st now; 0.0285).** The lowest measured loop rate of any generative model
on the board (0.09%, 2 pages; Falcon-OCR v1's 0.00 is by construction, its layout route reports no finish
reason), and the best content CER (0.0184). Its CI overlaps both dots rows. The driver
ports Datalab's own vLLM client (`chandra-ocr` v0.2.0: `ocr_layout` prompt, image scaling) with one
deliberate difference: the vendor client resamples a looping page up to six times at a raised
temperature, and this driver makes one greedy attempt, like every other row. The model answers in
HTML layout blocks; the normalizer applies the vendor's own HTML-to-markdown conversion, minus
figure blocks (the vendor writes a hashed image link and an alt-text description into them).
Its diplomatic CER (0.093) is much worse than its reading CER. Part of that is markup, which the
diplomatic lane does not strip: the converted text carries about 22,000 HTML tags (tables stay
HTML, `<sup>`/`<sub>`) and 3,500 markdown escapes. Weights: modified OpenRAIL-M (free for research,
personal use and startups under $2M; not for use competing with Datalab's API).

**lightonai/LightOnOCR-3-4B (5th when added, 4th now; 0.0312) and -0.8B (9th when added, 14th now; 0.0455).** Both improve on
LightOnOCR-2-1B (0.0489), and both cut its sparse/blank hallucination by a factor of five or more
(2.28 and 2.80 against 15.79). The 4B is better than LightOnOCR-2 on every volume; the Latin
volume is the hardest for both sizes (0.091 and 0.115). Both run the card's request (image only,
2048 px, temperature 0.2 / top_p 0.9) on `vllm/vllm-openai:v0.30.0`, not the default
vLLM image (see *Serving images*), because LightOn's repo says 0.27.1 makes these models loop. Apache-2.0.

**datalab-to/indra-ocr (17th when added, 21st now; 0.0642).** A CPU pipeline of small ONNX models: the whole 2,165-page
run took one 8-vCPU job. It ties Tesseract on the headline, reads French best of any row
(`histoirenaturell10cuvi` 0.015), and is weakest on the Conchologia plate volume (0.120). It
recovers only 8% of caption tokens (the 4B recovers 70%). The package's markdown drops only page
headers and footers by label, so the caption loss happens in its detection, not in
post-processing. Weights: modified OpenRAIL-M (free for research, personal use and startups under
$20M; not for use competing with Datalab's API).

**nvidia/Nemotron-3.5-Parse (15th when added, 20th now; 0.0611; added 2026-10-25).** Run on the same pinned benchmark,
norm, scorer and post-processing version; combining all 21 scorecards leaves every other row's
numbers unchanged. Three things hold it back, in order of size.

*Blank pages.* On blank and near-blank pages it often writes fluent modern English that is not on
the page ("…provided by the National Natural Science Foundation, which is based on the National
Natural Science Foundation…") and loops until the token cap. 142 pages (6.6%) loop, 141 of them
sparse/blank (a third of that stratum; 99 are Conchologia plates), and the sparse/blank pages that
do finish score 13.88 against 1.8–3.1 for the other recent specialists. Looped pages are excluded
from CER reading and the other aggregates. The headline scores them as pages with no output, which
costs nothing on a page with no reference text, so it moves only from 0.0575 to 0.0582; read its
Loop % beside it.

*Accents.* It drops diacritics the page has: é→e alone accounts for about 9,800 substitutions on
content pages, â→a 8,200, è→e 4,600, with ä, ü, ö, ê, à, æ and œ following. The raw completions
already lack them, so this is the model, not the renderer. A diagnostic re-score with diacritics
folded on both sides (`scripts/diag_accent_folded.py`; not a board metric, the reading lane keeps
accents on purpose) lowers its CER by 0.0094, against 0.0003–0.0044 for every other row, and
would have placed it 13th on CER reading when added; on content pages it would score 0.0386, level with LightOnOCR-3-0.8B
(0.0398). The same harness with folding switched off reproduces the board exactly. The card's repetition penalty is
not the cause: on 75 accent-heavy content pages (25 each from the French, German and Conchologia
volumes) it keeps 30.5% of the GT's accents at 1.1 and 31.1% at 1.0. The loss depends on the
language: German umlauts survive (73–87%), French accents mostly do not (13–23%), and Conchologia's
Latin â/æ almost never do (5%). With accents folded those pages score about 0.008, so the letters
themselves are read well.

*Italics.* It marks italics with underscores (`_Corvus corax_`, 5,881 spans), which the frozen
scorer does not strip. The normalizer unwraps them (`strip_underscore_emphasis`), as it removes
other models' markup; the GT holds one underscore across all content pages. That moved the row
from 0.0648 to 0.0611.

On content pages it scores 0.0480. It reads French best (0.045) and Latin worst (0.089), and
recovers 54% of caption tokens. Every decoding and serving setting is the card's: the six-token
default prompt, temperature 0, top-k 1, repetition penalty 1.1, 8,744 output tokens, special
tokens kept, and the card's H100 `vllm serve` flags on vLLM 0.26.0, NVIDIA's stated reference
runtime. The architecture needs NVIDIA's vLLM plugin, installed into the default vLLM image under
NVIDIA's own inference lock (`docker/nemotron-parse-35/`). Plugin defaults are kept: one-token MTP
speculative decoding (lossless under greedy decoding) and FlashAttention 3, hence an H200. This is
the card's single-pass mode; the double and triple passes behind its headline ParseBench number
re-read table and chart crops, which this corpus barely has. The normalizer applies NVIDIA's own
renderer (`render_markdown`, default options) at the served revision; a plain strip of the
coordinate and class tokens scores slightly worse. Weights and plugin: OpenMDW-1.1; tokenizer MIT.

## Two rows added 2026-10-26

Both rows use the same pinned benchmark, norm, scorer and post-processing version as the rest of
the board. Combining all 23 scorecards leaves every earlier row's numbers unchanged.

**ATH-MaaS/OvisOCR3 (7th when added, 13th now; 0.0382).** The 0.8B successor to OvisOCR2, run with the card's
`document_markdown` prompt, which is OvisOCR2's prompt word for word. On content pages the two are
level (0.0284 against 0.0280). The whole gap is on sparse/blank pages (10.38 against 2.79): on 111
of the 428, mostly Conchologia plates (70) and Birds plates (39), it writes a note about the page
instead of nothing — "Based on the image provided, there is no readable text, charts, or formulas
present. The image appears to be a blank page with a pale yellow background… Therefore, the
extracted content is empty." Its CI overlaps OvisOCR2's and most of the rows from 3rd to 9th.
10 pages (0.46%) loop. Default `vllm/vllm-openai:v0.26.0`. Apache-2.0.

**tiiuae/Falcon-OCR v1.5 (7th when added, 9th now; 0.0335; added 2026-11-23).** TII replaced the weights in the same Hub repo on
2026-09-11, so this is a second row, not an update: the first release stays on the board as
`tiiuae/Falcon-OCR` and this one is keyed `tiiuae/Falcon-OCR@v1.5`. It runs on the vendor image
pinned by digest, which bakes the v1.5 weights (hash checked in the job), on the end-to-end route
the v1.5 card recommends: one request per page, no layout step. The layout route on the same image
scores 0.1802, worse than the first release's 0.1384 on that route.

The pipeline reports no finish reason, but it reports the output token count. 19 pages used the
route's full 8,192-token budget and are counted as truncations, the rule every other row gets from
its finish reason (`consolidate_run.py --token-cap`). Scored as text those 19 pages carry 197,252
inserted characters and the row reads 0.0942. The first release's row has no such count applied:
its layout route sums tokens over regions, so a capped region does not show as a capped page.

Two pages came back with empty text and a vLLM transport error inside the pipeline's JSON, under an
HTTP 200. They were re-run on the same image and both succeeded. Its interval
overlaps most of the board, the first row included.

**SoMarkAI/OXR-1.0 (22nd when added, 27th now; 0.1117).** A pipeline, like Falcon-OCR: a D-FINE layout model finds
regions, a 1.5B VLM reads each one and sets the reading order, and the vendor API assembles the
page. The board scores the vendor's `/v1/parse/sync` endpoint with its default settings. The CI is
the widest on the board ([0.0334, 0.1790]) because a minority of pages carry most of the error:
the worst 50 pages hold 60% of all edits. Two things put it there, and both are extra text rather
than misreading. Recall (0.955) is level with olmOCR-2, Qwen3.5-9B and the Baidu rows (0.954–0.959), and on sparse/blank pages it
mostly writes nothing (2.11).

*Text read twice.* On 273 of the 1,737 content pages the layout model returns a region together
with smaller regions inside it, and the pipeline reads both, so the same passage appears twice.
Those pages carry 64% of the row's edits. Conchologia is hit hardest: 140 of its 419 content pages,
43 of them coming out at more than 1.5 times the reference length. The pipeline has an opt-in
cleanup for this (`full_overlap_dedupe`), which is off by default and runs a different chain of
clean-ups when on. The board keeps the shipped default, as for Falcon-OCR; the vendor's benchmark
notes do not say which setting their published numbers used.

*Runaway leader dots.* On three Trudy contents and index pages one region comes back with thousands of
`. . .` — 16,421 characters for a three-line entry whose dot leader has about 20 dots — and the
page number never appears. That is a repetition loop up to the per-region generation cap, but the
API reports no finish reason, so, as with Falcon-OCR, it cannot be counted in Loop % and is scored
as text. These three pages carry 18% of the row's edits.

The vendor's plugin and entrypoint require vLLM 0.25.1, so the row runs on an image built
unmodified from the vendor's `docker/Dockerfile.allinone`, not the default vLLM image (see *Serving images*).
Weights are downloaded at the pinned revision when the job starts rather than mounted: on
2026-10-26 the Jobs model mount served some small repo files with the wrong size, and the vendor's
plugin install failed on a truncated `pyproject.toml`. Licence: Apache-2.0 with additional
commercial-use thresholds.

## One row added 2026-10-27

Same pinned benchmark, norm, scorer and post-processing version as the rest of the board.
Combining all 24 scorecards leaves every earlier row's numbers unchanged. Provenance:
`data/full-2026-08/provenance/unlimited-ocr2.json`.

**baidu/Unlimited-OCR-2 (6th when added, 6th now; 0.0328).** The successor to Unlimited-OCR (15th when this row was
added, 19th now; 0.0575), released the same day, and the largest version-to-version gain on the
board: the headline error falls by almost half and every volume improves. Conchologia drops from
0.091 to 0.028 and the Latin volume from 0.185 to 0.118, still the hardest volume for this row, as
for most. The other change is on sparse/blank pages: 1.90 against v1's 16.19, the third-lowest on
the board after SmolDocling (1.21) and dots.ocr (1.79). On most plates it returns one whole-page
`image` block and no text. Three pages (0.14%) loop, two of them sparse Latin pages. Its CI
overlaps every row from 1st to 16th when added, v1 included: with six volumes to resample, a halving on the
point estimate is still inside the volume-to-volume spread, so read the gain from the per-volume
numbers, which all move the same way.

Its median page CER (0.0173) sits with OvisOCR2 and OvisOCR3 (0.0186, 0.0175), well above dots.ocr,
chandra-ocr-2 and olmOCR-2 (0.003-0.006): few pages are bad, but two in three content pages carry
some error. On a sample of median pages the edits are small and spread out: a modern spelling for a historical one
("Brunsvic" read as "Brunswick", "Massachusets" as "Massachusetts"), a misread letter in a
small-caps heading ("SYLVIINÆ" as "SYLVILNÆ"), and a drop capital split from its word ("AN" as
"A N"). Caption tokens recovered: 54%, about the same as Qianfan-OCR and Nemotron-3.5-Parse, and up
from v1's 45%.

The model reads many pages per request; this row sends one page per request, as the benchmark scores
pages, and uses the card's single-page settings: tiled ("gundam") encoding, the card's no-repeat
n-gram guard with window 128, 8,000 output tokens, temperature 0. Its raw output is
`<BLOCK>type[box]<FORK>text` blocks; the normalizer runs Baidu's own Markdown converter
(`utils/process_unlimitedOCR2.py`, vendored verbatim) and drops the figure placeholder links it
writes, as for OXR-1.0. Running heads and page numbers are kept, as for Unlimited-OCR. There is no
vLLM support for v2: the row runs Baidu's SGLang wheel from the model repo on
`lmsysorg/sglang:v0.5.20-cu130` (see *Serving images*). 2,165 pages took 42 minutes
on one RTX PRO 6000. MIT.

*Why one page per request.* A diagnostic run of the model's multi-page mode (16 consecutive pages
per request, base mode at 1280 px, as in the uv-scripts recipe) scored 0.247. Most of that is page
attribution around plates, not reading: in Conchologia, 108 of 297 pages with text carry the next
page's text, though every request returned the right number of pages. On the three volumes without
plates it is level with or better than one page per request in the same mode (Trudy 0.050 against
0.060), but still behind this row's tiled single pages, which are worth more than the context: one
page per request in base mode scores 0.0503. Not a board row; the driver and results are on the
`diag/uocr2-multipage` branch.

## One row added 2026-10-28

Same pinned benchmark, norm, scorer and post-processing version as the rest of the board.
Combining all 25 scorecards leaves every earlier row's numbers unchanged. Provenance:
`data/full-2026-08/provenance/minicpm-ocr.json`.

**openbmb/MiniCPM-OCR-1.0 (8th when added, 8th now; 0.0368).** A pipeline, like OXR-1.0 and kraken: OpenBMB's
`minicpm-ocr` SDK finds regions with PP-DocLayoutV3, a 1.3B model reads each region with a
prompt for its type (text, table, formula), and the SDK joins the results in reading order.
Its median page CER (0.0059 when added, 0.0058 now) is the sixth-lowest on the board, close to chandra-ocr-2 and
dots.ocr. On the Birds volume it has the board's lowest error (0.0065, against 0.0141 for
dots.mocr). The Latin volume is its hardest (0.128, 14th): long s comes out as "f"
("Infpeftore"), as for most rows. Its CI overlaps every row but Nemotron-3.5-Parse, DeepSeek-OCR,
SmolDocling and Falcon-OCR.

The row keeps footnotes and side notes. The SDK reads page numbers, running heads, footers,
footnotes and side notes, then by default leaves all five out of the Markdown. The benchmark
scores footnotes as body text and every other row outputs them, so the row runs with
`--keep-labels footnote aside_text`. With the SDK defaults the same model scores 0.0509 (15th);
most of the difference is deletions (109,000 characters against 61,000). With footnotes kept it
recovers 98% of footnote tokens. Running heads and page numbers stay out, as the SDK ships.

Most of what remains is plates. Of the 150 content pages where it recovers less than half the
text, 123 are in Conchologia, and the median output there is 6 characters: the layout model
marks the plate as one figure, the SDK writes an image placeholder (dropped, as for OXR-1.0),
and the figure numbers and printer's line the ground truth carries are lost: 16% of caption tokens
recovered, among the lowest on the board. These pages are short, so the cost on the headline is
small. On the index pages of the same volume the model returns the two-column index as an HTML
table read across, which half the board also gets wrong (about 0.69 on those pages, under the
previous norm; see *Index tables are read one column group at a time*).

The model has no vLLM release support yet, so the row runs on a vLLM nightly (5d35ce3) with
OpenBMB's transformers pin and the SDK in its own environment, built into a public image,
`cr.hf.co/davanstrien/minicpm-ocr` (see *Serving images*). Decoding uses the
matching DSpark draft model, which changes speed, not output. The producer is the uv-scripts
recipe `ocr/minicpm-ocr.py` at 210c5cf, copied byte-for-byte to
`drivers/minicpm-ocr-port.py`. 2,165 pages took 49 minutes on one RTX PRO 6000. Apache-2.0.

## One row added 2026-10-30

Same pinned benchmark, norm, scorer and post-processing version as the rest of the board.
Combining all 26 scorecards leaves every earlier row's numbers unchanged. Provenance:
`data/full-2026-08/provenance/surya-ocr25.json`.

**datalab-to/surya-ocr-2.5 (12th when added, 11th now; 0.0432).** A 689M VLM that does layout and OCR in one pass,
run through Datalab's `surya-ocr` package (0.23.0) exactly as its `surya_ocr` command runs it:
one full-page request per page, the package's parser and blank-region filter, and its block-mode
fallback when a full-page answer fails. It tied olmOCR-2 on the headline when added (0.0432; olmOCR-2 is 0.0321 since the
front-matter fix below), with a much narrower CI, which now overlaps every row except chandra-ocr-2,
PaddleOCR-VL-1.8, Nemotron-3.5-Parse, tesseract-5, both DeepSeek-OCR rows, SmolDocling and Falcon-OCR. Median page CER 0.0181. No loops and
no errors: the package never keeps a capped full-page answer, and only one page fell back to
block mode. On sparse/blank pages it scores 2.62, with the recent specialists; 347 of the 428
come back empty. One blank Cuvier leaf comes back as a paragraph of invented pseudo-German.

Index pages carry almost half its error. The model writes the multi-column indexes of
Conchologia and Birds as HTML tables, and the frozen reading lane reads a table row by row,
which interleaves the index columns. The 53 content pages with a table hold 45% of its
content-page error (CER 0.44 on those pages, 0.023 on the rest). Half the board meets the same
problem on these pages (see MiniCPM-OCR-1.0 above). Norm 2026-10-30a reads these tables one column
group at a time, which takes the row to 0.0351 (10th on CER reading); see *Index tables are read one column group
at a time*. The
Latin volume is its hardest (0.116), as for most rows.

Page headers and footers are kept. The package returns them as ordinary text blocks and drops
nothing; the normalizer renders the blocks with chandra-ocr-2's converter (same vendor, same
labels) without chandra's header/footer drop. Figures are not read by the package and add no
text, so plate-number labels inside figures are lost, as for MiniCPM-OCR-1.0.

Every setting is the package default. Datalab's own benchmark harness (`omni_parse_bench`)
runs this checkpoint the same way, with one difference: it turns on `SURYA_FULLPAGE_REGEN`,
which re-asks a looping or unparseable full-page answer at rising temperature. A diagnostic run
with it on scored 0.0443: it fired on no page, so the 0.0011 gap is run-to-run variation (993 of
2,165 first completions differ between the two runs; 169 pages' scored text differs). The
package normally starts vLLM in Docker; on Jobs the driver starts the same image
(`vllm/vllm-openai:v0.25.1`, the package's pin, by digest) with the flags the package's launcher
sets, serves the checkpoint at a pinned commit, and lets the package attach to it. 2,165 pages
took 27 minutes on one A100 80 GB. Weights: modified OpenRAIL-M (free for research, personal use
and startups under $5M; outputs carry the same licence).

## Fix: olmOCR-2 blank pages (2026-10-30)

olmOCR-2 is prompted to start every answer with a YAML front matter (language, rotation, table and
diagram flags). On a blank page it answers with the front matter alone. The post-processing rule
that drops the front matter required a line after the closing `---`, so on those 342 pages, all in
the sparse/blank stratum, the YAML itself was scored as the page's transcription. Those pages now
score as empty output. olmOCR-2 moved from 0.0432 (11th) to 0.0321 (6th) under norm 2026-07-20a; its sparse/blank CER
from 13.64 to 1.96. Content pages, recall and every other row are unchanged. The CI
[0.0151, 0.0510] stays wide and overlaps every row except Falcon-OCR. The fix changes one rule that
only this row uses, so it is made without a post-processing version bump, as for Falcon-OCR's
token strip; only olmOCR-2 was re-normalized and re-scored.

## Index tables are read one column group at a time (norm 2026-10-30a)

Re-scored 2026-10-30 from the cached outputs of all 26 rows; no model was re-run. The rule is
board-wide and the same for every row; nothing in it names a model.

**The problem.** Conchologia, Birds and the Russian entomological volume have list pages printed
in two or three columns: "planidens, Mich. …… XXXI. 190" down the left half, the next letters down
the right. The ground truth reads one printed column top to bottom, then the next. Many models
write such a page as one HTML or markdown table, with each printed column spanning several table
columns (name | plate | species), and the old reading lane stripped the tags row by row — so it
read across the page and interleaved the two printed columns. A model that had read every entry
correctly scored around 0.6 CER on those pages, as a penalty for output style rather than for
misreading. Models that wrote one table per printed column, or plain lines, were not affected.

**The rule.** If a table's first row is a header whose non-empty labels repeat — `[ , Plate.,
Species., , Plate., Species.]`, `[Vol. page] × 3` — the labels are compared ignoring case and
punctuation, and the number of repeats r is taken from them. The data columns are then split into
r equal-width groups (width = data columns / r, so a header that lost a blank cell, or a
four-cell header over six data columns, still splits 3 + 3), and each group is read top to bottom
before the next. Every other table is read as before: no repeated header, a data width that r does
not divide, a headerless grid, a caption or stray text inside the table, or a nested table. Cell
text is passed through unchanged, so only the order of cells moves. The ground truth contains no
tables, so its scoring is unchanged. Real data tables keep the row-major reading the ground truth
uses for them; an errata grid (chandra-ocr-2 on page 12342054) is a test fixture.

**What moved.** 193 page-rows on 35 pages in three volumes changed: 181 better, 12 worse. Every page
with no regrouped table scores exactly as before (`scripts/rescore_cached.py` asserts this for
every row). Token recall is order-free and does not move at four decimals. Of the 12 worse
page-rows, seven are tables whose cells the model had itself misaligned or padded with extra
columns (DeepSeek-OCR-2, Unlimited-OCR, OXR-1.0, Indra OCR), so grouping by column moves wrong cells
together. Three are Indra OCR pages that move by under 0.003. On two Falcon-OCR pages the model wrote
the same table twice; read in the right order, the duplicate now costs more insertions than the
interleaved reading did.

"Before" is the board after the olmOCR-2 front-matter fix above.

| Rank (before → after) | Model | CER reading before | CER reading after | Pages better / worse |
|---|---|---:|---:|---:|
| 2 → 1 | rednote-hilab/dots.mocr | 0.0237 | 0.0211 | 8 / 0 |
| 3 → 2 | datalab-to/chandra-ocr-2 | 0.0285 | 0.0214 | 17 / 0 |
| 1 → 3 | rednote-hilab/dots.ocr | 0.0235 | 0.0224 | 4 / 0 |
| 5 → 4 | lightonai/LightOnOCR-3-4B | 0.0312 | 0.0247 | 16 / 0 |
| 6 → 5 | allenai/olmOCR-2-7B-1025-FP8 | 0.0321 | 0.0279 | 11 / 0 |
| 4 → 6 | ATH-MaaS/OvisOCR2 | 0.0305 | 0.0299 | 3 / 0 |
| 7 → 7 | baidu/Unlimited-OCR-2 | 0.0329 | 0.0329 | 0 / 0 |
| 9 → 8 | openbmb/MiniCPM-OCR-1.0 | 0.0368 | 0.0334 | 8 / 0 |
| 8 → 9 | kraken/PP-OCRv6-medium | 0.0338 | 0.0338 | 0 / 0 |
| 12 → 10 | datalab-to/surya-ocr-2.5 | 0.0432 | 0.0351 | 20 / 0 |
| 13 → 11 | lightonai/LightOnOCR-3-0.8B | 0.0455 | 0.0363 | 23 / 0 |
| 10 → 12 | ATH-MaaS/OvisOCR3 | 0.0382 | 0.0373 | 3 / 0 |
| 11 → 13 | PaddlePaddle/PaddleOCR-VL-1.6 | 0.0392 | 0.0392 | 0 / 0 |
| 14 → 14 | lightonai/LightOnOCR-2-1B | 0.0489 | 0.0408 | 20 / 0 |
| 15 → 15 | zai-org/GLM-OCR | 0.0491 | 0.0491 | 0 / 0 |
| 16 → 16 | Qwen/Qwen3.5-9B | 0.0507 | 0.0498 | 3 / 0 |
| 17 → 17 | baidu/Qianfan-OCR | 0.0575 | 0.0575 | 0 / 0 |
| 18 → 18 | baidu/Unlimited-OCR | 0.0604 | 0.0575 | 9 / 1 |
| 19 → 19 | nvidia/Nemotron-3.5-Parse | 0.0611 | 0.0575 | 10 / 0 |
| 21 → 20 | deepseek-ai/DeepSeek-OCR-2 | 0.0620 | 0.0614 | 2 / 1 |
| 20 → 21 | deepseek-ai/DeepSeek-OCR | 0.0617 | 0.0616 | 1 / 0 |
| 22 → 22 | datalab-to/indra-ocr | 0.0642 | 0.0621 | 6 / 5 |
| 23 → 23 | tesseract-5 | 0.0642 | 0.0642 | 0 / 0 |
| 24 → 24 | ds4sd/SmolDocling-256M-preview | 0.0660 | 0.0660 | 0 / 0 |
| 25 → 25 | SoMarkAI/OXR-1.0 | 0.1117 | 0.1104 | 7 / 3 |
| 26 → 26 | tiiuae/Falcon-OCR | 0.1425 | 0.1384 | 10 / 2 |

**The top three on CER reading were tied, before and after.** dots.mocr 0.0211 [0.0137, 0.0281], chandra-ocr-2
0.0214 [0.0151, 0.0279] and dots.ocr 0.0224 [0.0156, 0.0294] have almost the same intervals. Before
the re-score dots.ocr (0.0235) and dots.mocr (0.0237) were already tied. The new order among the
three is not a measured difference; read it as a tie. The whole effect comes from about 35 index
pages, so a row's move says how it writes index tables, not how well it reads.

**Known limits.** A headerless grid (the first row is already data) is left row-major, and so is a
header with a misspelt label (`Plafe.`); both still interleave. olmOCR-2 writes several Conchologia
indexes that way, and dots.ocr, LightOnOCR-3-0.8B, OvisOCR3 and DeepSeek-OCR-2 one or two each.
Catching them as well would move olmOCR-2 by about 0.0005 and dots.ocr by about 0.0004, without
changing the top-three tie. A model that prints the two columns as interleaved plain lines gets no
help: plain text carries no column structure to recover, and that is a reading-order error.

The sections above describe each row as it was added (under norm `2026-07-20a`, or `2026-10-30a`
for Falcon-OCR 1.5); only the headline table at the top is current. The ranks in this table are by
CER reading, which ordered the board before it moved to CER all pages.

## Normalizer edge-case fixes (norm 2026-11-30a)

Re-scored 2026-11-30 from the cached outputs of all 27 rows; no model was re-run. Five small
normalizer bugs surfaced in an audit and were fixed together under `norm 2026-11-30a`:

- **Line-end em/en-dashes no longer merge words, and leading dashes are dash-style symmetric.**
  Previously `_HYPHENS` mapped `–`/`—` to `-` before de-hyphenation, so `word—\nnext` became
  `wordnext`, and markdown bullet stripping only matched ASCII `-` (so `— 348 —\nBody` and
  `- 348 -\nBody` normalized differently and were not idempotent). De-hyphenation now runs before
  dash unification and matches word-end hyphens (`(?<=\w)[-\u2010\u2011]`) only; leading list-bullet
  and horizontal-rule stripping match all dash variants, and NFKC + invisible-char removal run
  before markup stripping (which also makes fullwidth pipes like `｜A｜` idempotent).
- **Acute quotes fold before NFKC** (`´hello´` → `'hello'` rather than decomposing `´` into a
  combining acute), while `_QUOTES` remains after NFKC so NFKC-emitted quotes stay idempotent.
- **Table regrouping guards:** `_group_major` requires the widest row width to be a majority of
  body rows (so one malformed wider row cannot shift every column's `step`), and `_pipe_tables`
  requires a markdown header separator row (`|---|---|`).
- **Literal `U+FFFD` in hypotheses** is remapped before alignment when the reference also carries
  `U+FFFD`, preventing it from pairing with the GT wildcard at zero cost and distorting edit counts.
- **Script classification** maps CJK ideographs (`"CJK"`) to `"han"` and stops classifying Hangul
  as `"han"`.

**What moved.** Zero rank changes across all 27 rows, and maximum `CER all pages` shift is `0.0002`
(`Nemotron-3.5-Parse`: `0.0582 → 0.0584`). Thirteen rows improved by `0.0001` (including
`chandra-ocr-2`: `0.0214 → 0.0213`, `Unlimited-OCR-2`: `0.0329 → 0.0328`, `dots.mocr`:
`0.0330 → 0.0329`, `MiniCPM-OCR-1.0`: `0.0334 → 0.0333`, `Surya OCR 2.5`: `0.0351 → 0.0350`), and
only two rows moved up (`OvisOCR2` `+0.0001`, `Nemotron-3.5-Parse` `+0.0002`). On `kraken`,
unspaced header dashes such as `148–\nmarginatis;` were previously fusing page numbers onto the
first body word, so fixing de-hyphenation lifted its furniture recall from `0.8306` to `0.8601`
(page headers `0.95`).

## One row added 2026-12-01

Same pinned benchmark, norm (`2026-11-30a`), scorer (`3.0`) and post-processing version (`3`) as
the rest of the board. Combining all 28 scorecards reproduces all 27 earlier rows with zero diffs.
Provenance: `data/full-2026-08/provenance/granite-docling-v2-2b.json`.

**ibm-granite/granite-docling-v2-2b (2nd when added, 3rd now; 0.0302 [0.0173, 0.0396]).** IBM's successor to
SmolDocling-256M (28th, 0.1252, 5.22% loops): 2.684B measured parameters in safetensors including
its three built-in MTP speculative-decoding heads (the model card lists 2.2B). Error drops by more
than 4× over SmolDocling with **0.00% loops** (all 2,165 pages finish with `stop`, **0** DocLang XML
parse errors — the highest-ranked row with a measured 0.00% loop rate), strong sparse/blank behaviour (`2.03`,
ahead of Chandra-OCR-2's `3.14` and LightOnOCR-3-4B's `2.28`), low median page CER (`0.0062`),
strong French (`0.0137`, ahead of Chandra-OCR-2's `0.0148`), Latin (`0.0547`) close to
Chandra-OCR-2 (`0.0530`), and `98.7%` footnote token recall (`40.6%` on captions). Its CI overlaps
the entire top tier from 1st through 13th.

**Input resolution matters dramatically.** Feeding raw 300–400 DPI BHL scans (`~2500×3400` px)
without client-side downscaling pushes 715 of 2,165 pages into Granite's 49-tile (`12,660` prompt
tokens) dense-tiling mode, where the model silently drops 450–700 character spans out of the middle
of clean paragraphs (`birdsofgreatbrit02butl` `0.0469`, `daschitinskelett00prel` `0.0514`, 1 malformed
XML page `8966806`, overall `0.0401` / rank 12 when added at `2.21 pages/s`). Downscaling client-side to
`--longest-edge 2048` (never upscaled, matching the model card's 144 DPI guidance and the existing
BHL driver clamp convention) moves those pages onto the `3×4 + 1` (`3,368`-token) grid, eliminating
the mid-paragraph omissions and XML failure (`birdsofgreatbrit02butl` `0.0138`,
`daschitinskelett00prel` `0.0231`, overall `0.0302` / rank 2 when added) while more than doubling throughput.
Remaining deletions (`45,392` of `95,782` edits, `47.4%`) are concentrated on multi-column
natural-history index pages (`Conchologia`, `Birds`), where Granite reads columns in the right order
without interleaving but converts dot-leader lines (`Mindoroensis, Brod. ....... IV. 15`) into clean
OTSL table cells without dot leaders (~1,000–1,300 deleted dots per index page).

The model outputs DocLang XML (`<doclang>` prompt, `skip_special_tokens=False`, temperature 0,
`max_tokens=16384`). The normalizer converts raw DocLang via `docling-core` (`2.109.0`, default
`BODY` layer, keeping page headers/footers dropped like Chandra-OCR-2 and IBM's card snippet;
`image_placeholder=""`, `include_picture_classification=False` to drop synthetic `"Natural image"` /
`"Picture group"` labels, and `escape_html=False` to avoid `&amp;` re-escaping). This is the first
board row driven directly by a pinned external `uv-scripts` recipe
(`davanstrien/uv-scripts@6635315:ocr/granite-docling-v2-saturate.py`, declared via `driver_source`
in `models.toml`) rather than a copied file in `drivers/`. 2,165 pages took 7.2 minutes of inference
(`4.99 pages/s`, `434 s`) on one RTX PRO 6000 with 3-token MTP. Apache-2.0.

## One row added 2026-12-03

Same pinned benchmark, norm (`2026-11-30a`), scorer (`3.0`), and post-processing version (`3`) as
the rest of the board. Combining all 29 scorecards reproduces all 28 earlier rows with zero diffs.
Provenance: `data/full-2026-08/provenance/paddleocr-vl-18.json`.

**PaddlePaddle/PaddleOCR-VL-1.8 (2nd; 0.0236 [0.0153, 0.0293]).** PaddlePaddle's official two-stage
pipeline: `PP-DocLayoutV4` detects quadrilateral regions and reading order, then the 0.959B
recognition VLM reads each crop through an in-job `vllm serve` (`v0.30.0`, card uses `v0.19.0`).
Compared with the single-stage `PaddleOCR-VL-1.6` row (15th, 0.0476, 6.47% loops), the two-stage
v1.8 pipeline cuts headline CER in half (`0` producer errors, `n = 2,165`). Its median page CER
(`0.0049`) ties `dots.ocr` for 3rd-lowest on the board, and its `0.0200` content CER trails only
`chandra-ocr-2` (`0.0184`) and `dots.mocr` (`0.0188`). Its 95% CI (`[0.0153, 0.0293]`) overlaps
`chandra-ocr-2` (`0.0213`) and rows 3rd–10th (plus wider-CI rows below), while separating cleanly
from `surya-ocr-2.5` (11th, `[0.0299, 0.0412]`), `LightOnOCR-3-0.8B` (14th, `[0.0343, 0.0514]`),
and `PaddleOCR-VL-1.6` (15th, `[0.0332, 0.0606]`). On languages it scores `0.0163` French, `0.0223`
English, `0.0318` German, and `0.0447` Latin (`pisciumquerelaee00sche` `0.0833`, vs. `0.128` for
`MiniCPM-OCR-1.0`).

The row keeps footnotes and side notes (`--keep-labels footnote aside_text`), matching the
`MiniCPM-OCR-1.0` precedent. PaddleX reads `footnote`, `aside_text`, `header`, `footer`, and
`number` in Stage 2, then drops all five during Markdown assembly by default
(`markdown_ignore_labels`). On the same benchmark with PaddleX's defaults, the model scores `0.0377`
(`[0.0312, 0.0465]`, tied 12th with `OvisOCR3` if substituted for this row), dropping all 355
already-OCR'd footnote blocks (`48,174` chars; `38.9%` footnote token evidence vs. `99.0%` with
`--keep-labels`). Across the 1,895 pages without footnotes or side notes, `--keep-labels` has zero
regression (`0.02552 → 0.02550`). Running heads, footers, and page numbers stay out, as PaddleX
ships (`0.2508` furniture recall). `use_layout_deform` stays at the card CLI default (`False`; BHL
pages are flat scans).

Four caveats show up in the diagnostics:
- **Loop rate (`0.00%`) is inferred, not measured by token cap.** Like `MiniCPM-OCR-1.0`, the
  in-process pipeline driver records neither per-region `finish_reason` nor token counts, so a
  region capped at the token limit would not be flagged automatically. Inspecting the outputs
  directly shows the two most repetitive pages are the two blank-leaf tables noted below, while the
  two pages with the longest output relative to reference are real index tables whose ground truth
  contains only the heading.
- **Diplomatic CER (`0.1205`) reflects HTML styling, not misreading.** Post-processing drops only
  PaddleX's unsaved figure-crop placeholders (`617` `<div ...><img src="imgs/img_in_*_box_*.jpg" /></div>`
  tags across `246` pages; same rule as `MiniCPM-OCR-1.0`, `OXR-1.0`, `OvisOCR2/3`, and
  `Unlimited-OCR-2`; zero effect on reading CER, diplomatic CER `0.1406 → 0.1205`). PaddleX's
  default `pretty=True` formatter still emits inline CSS (`style='text-align: center; word-wrap: break-word;'`)
  on `4,076` of `4,105` `<td>` cells across `27` pages and `<div style="text-align: center;">`
  around captions; those tags are stripped symmetrically in the reading lane and left untouched in
  the diplomatic lane, just as `chandra-ocr-2` (`0.0930`) and `surya-ocr-2.5` (`0.1113`) keep their
  vendor HTML.
- **Two blank-leaf table hallucinations drive `sparse_blank` CER (`3.78`).** On Cuvier leaves
  `4443615` and `4443606` (`ref = 0`), `PP-DocLayoutV4` flagged a `table` box and the VLM emitted
  large Chinese `序号` HTML tables (`5,606` reading edits total — `7.5%` of all remaining errors;
  without those two leaves, headline CER is `0.0218`).
- **Plate captions remain partial (`36.0%`),** though more than double `MiniCPM-OCR-1.0`'s `16%`.

Like Granite Docling V2 2B, this row is driven directly by a pinned external `uv-scripts` recipe
(`davanstrien/uv-scripts@fb8cceb:ocr/paddleocr-vl-1.8.py`, declared via `driver_source` in
`models.toml`; staged by `hf jobs uv run` into `/data/paddleocr-vl-1.8.py`, SHA-256 `94d05dcd…`)
rather than a local copy in `drivers/`. It ran on public image
`cr.hf.co/davanstrien/paddleocr-vl-1.8:1.8-vllm-0.30.0` (recorded by tag in `job.docker_image`,
built digest `sha256:81e57ade…`; `PP-DocLayoutV4` resolved at runtime at `d77d2986…` without a
recipe-side revision pin). 2,165 pages took 31.6 minutes of job runtime on one RTX PRO 6000
(26.5 minutes of inference at `1.36 pages/s`, plus vLLM startup and Hub upload). Apache-2.0.

## Three CPU ONNX rows added 2026-12-15

Same pinned benchmark, norm (`2026-11-30a`), scorer (`3.0`), and post-processing version (`3`) as
the rest of the board. Combining all 32 scorecards reproduces all 29 earlier rows with zero diffs.
Provenance: `data/full-2026-08/provenance/{liteparse-ocria-nano,indra-ocr-12,indra-tiny-v1}.json`.

**llamaindex/OCRia-nano-1 (15th; 0.0462 [0.0285, 0.0598]).** An 8.16M-parameter CPU ONNX pipeline
(line detector, script router, four CTC recognisers, and LayoutNet) driven in-process by LlamaIndex's
`liteparse==2.22.0` (`drivers/liteparse-ocria-nano-port.py`, contributed via PR #26 and pinned to
`v1.0.1` commit `fcc83535`). Content CER is `0.0441`, diplomatic CER `0.0765`, median page CER
`0.0143`, sparse/blank `2.27`, recall `0.9335`, and `0.00%` loops (`0` errors, `375` clean empty
pages). Across volumes it scores `0.0247` French (*Cuvier*), `0.0261` English (*Birds*), `0.0350`
German (*Daschitinskelett*), `0.0538` *Trudy*, `0.0622` *Conchologia*, and `0.1397` 18th-c. Latin
(*Piscium*), with `94.8%` footnote recall and `21.0%` caption recall. The `v1.0.1` release added
`rec_latin.u8.onnx` for x86-64 CPUs without AVX-512 VNNI, resolving an earlier AMD EPYC int8
regression (`0.0654 → 0.0462`). Ran across 4 parallel `cpu-upgrade` shards (`17m58s` wall / `4,228s`
total CPU).

**datalab-to/indra-ocr@v1.2.0 (18th; 0.0513 [0.0248, 0.0732]).** Datalab's `indra-ocr==1.3.0`
default variant (`v1.2.0` tag, commit `a04fa100`, ~114 MB download; 16.9M measured parameters across
20 active ONNX graphs plus n-gram `lm*.npz` tables; default `math=True`, `furniture=False`). The
earlier `v1.1.0` row (`datalab-to/indra-ocr`, `0.0620`) stays on the board untouched. Compared with
`v1.1.0`, `v1.2.0` lowers headline error by `0.0107` (`0.0492` content CER, `0.0081` median page
CER, `2.27` sparse/blank, `0.9554` recall, `0.00%` loops), cutting *Conchologia* from `0.120` to
`0.0797`, *Piscium* to `0.1097`, *Trudy* to `0.0617`, *Daschitinskelett* to `0.0409`, *Birds* to
`0.0268`, and *Cuvier* to `0.0139`. Diplomatic CER (`0.1066`) remains much wider than reading CER
because of orthography folding and emitted tables/markup, and plate caption recall stays low
(`8.8%`, vs. `96.9%` on footnotes). Ran all 2,165 pages on one 8-vCPU `cpu-upgrade` job in `6m23s`
(`382.8s`, `5.66 pages/s`). Weights: modified OpenRAIL-M (free for research, personal use, and
startups under $5M in funding or revenue; code Apache-2.0).

**datalab-to/indra-ocr@tiny-v1 (20th; 0.0537 [0.0277, 0.0725]).** The sub-1 MB browser/CPU variant
from `indra-ocr==1.3.0` (`tiny-v1` tag, commit `319efa31`): **983K parameters (975 KB of weights)**
across 6 ONNX graphs using INT8/INT4/FP16 (`det`, `rec`, `order`, `orient`, `tsr_split`, `tsr_rel`),
with no language model (`lm.npz`), math, handwriting, or non-Latin OCR. Despite a ~117× smaller
download than `v1.2.0`, headline CER increases by only `+0.0024` (`0.0515` content CER, `0.0111`
median page CER, `2.35` sparse/blank, `0.9387` recall, `0.00%` loops), ahead of `Indra OCR (v1.1)`
(`0.0620`), `Tesseract 5` (`0.0642`), and several multi-billion-parameter VLMs on headline CER.
Per-volume CER: `0.0178` *Cuvier*, `0.0293` *Birds* (`0.0033` median page CER), `0.0415`
*Daschitinskelett*, `0.0719` *Trudy*, `0.0736` *Conchologia*, and `0.1329` *Piscium*; caption
recall is `4.3%` (`96.4%` footnotes) and diplomatic CER is `0.1126`. A 20-page strided check
between Apple Silicon (`arm64`) and AMD EPYC (`x86_64`) on `onnxruntime==1.32.0` was 20/20
byte-identical. Ran all 2,165 pages on one 8-vCPU `cpu-upgrade` job in `5m48s` (`347.7s`,
`6.23 pages/s`). Weights: modified OpenRAIL-M ($5M cap; code Apache-2.0).

## Caveats

- **Wide CIs by design.** The ground truth spans six volumes (books), and the bootstrap resamples
  volumes, not pages — so CIs are honest about book-to-book variation and correspondingly wide.
  Where CIs overlap, the order is not established.
- **Loop % is also a selection effect.** See the note under the table: excluding looped pages
  flatters heavy loopers' CER reading and other numbers. The headline counts a looped page as
  missed text, but a loop on a page with no reference text costs it nothing. The column exists so
  that this is visible.
- **Numbers from earlier scorer versions are not comparable.** The scorer moved to count-aware
  semantics (3.0), the normalizer is frozen at `2026-11-30a` (em-dash/quote/table/wildcard/CJK
  fixes; `2026-10-30a` index tables and `2026-07-20a` before that), and post-processing is versioned
  (registry `3`, stamped on every scorecard row and refused board-wide if mixed). Every number
  here was re-scored from cached raw model output under that frozen trio. If you saw different
  values in earlier working notes — including a dots.mocr at 0.2665 and DeepSeek rows scored on
  raw grounding markup — this is why.
- **Ground-truth caveats** (known transcription conventions and their handling) are documented in
  [DESIGN.md](DESIGN.md).
- **Scoring fails closed.** A producer error or missing page makes a model ineligible for ranking;
  its metrics may still be shown as conditional diagnostics. No model on the current board is in
  that state — two models that could not meet the bar are held off the board instead (below).

## What counts as a score

**We ran the inference ourselves, for every model on the board** — a pinned container image, a
pinned model revision, a pinned script commit, and the id of the job that produced each score,
with the per-model records generated from the runs themselves in
[`data/full-2026-08/provenance/`](data/full-2026-08/provenance/). That is what lets a score be
attributed to the named model: a hosted inference router does not record which provider served a
request, at what quantization, or under what serving configuration — and character error rate is
sensitive to all three.

surya-ocr-2 was held back from v1 because its library run could not meet that bar; its
successor, Surya OCR 2.5, is on the board through a driver that does. PaddlePaddle's PP-OCRv6
joins once its run meets the same bar. Note that PaddlePaddle's PP-OCRv6 is a different model from the `kraken/PP-OCRv6-medium` row
above, which shares the architecture but not the publisher or the training corpus.

## Serving images

Every row's exact image is pinned in its provenance file (`job.docker_image` in
[`data/full-2026-08/provenance/`](data/full-2026-08/provenance/)). Rows served by vLLM use
`vllm/vllm-openai:v0.26.0` unless the model needs otherwise; these rows do not:

| Row | Image | Why |
|---|---|---|
| LightOnOCR-3-4B, LightOnOCR-3-0.8B | `vllm/vllm-openai:v0.30.0` | LightOn's repo says 0.27.1 makes these models loop |
| Nemotron-3.5-Parse | `vllm/vllm-openai:v0.26.0` + NVIDIA's vLLM plugin | the architecture needs the plugin, installed under NVIDIA's inference lock |
| OXR-1.0 | `cr.hf.co/davanstrien/oxr` (vendor `Dockerfile.allinone`, vLLM 0.25.1) | the vendor's plugin and entrypoint require vLLM 0.25.1 |
| Unlimited-OCR-2 | `lmsysorg/sglang:v0.5.20-cu130` + Baidu's SGLang wheel | no vLLM support for v2 |
| MiniCPM-OCR-1.0 | `cr.hf.co/davanstrien/minicpm-ocr` (vLLM nightly 5d35ce3 + SDK) | the architecture is not in a vLLM release yet |
| PaddleOCR-VL-1.8 | `cr.hf.co/davanstrien/paddleocr-vl-1.8:1.8-vllm-0.30.0` (vLLM 0.30.0 + isolated `/opt/paddle` cu129 venv) | two-stage `PP-DocLayoutV4` + `vllm serve` pipeline; PaddlePaddle 3.4.0 cu129 avoids silent `cu126` failures on Blackwell and keeps OpenCV/Paddle isolated from vLLM |
| Falcon-OCR (v1 and 1.5) | `ghcr.io/tiiuae/falcon-ocr` (vendor image, one digest per row) | vendor pipeline port |
| Surya OCR 2.5 | `vllm/vllm-openai:v0.25.1` (by digest) + `surya-ocr` 0.23.0 in its own environment | the package's own vLLM pin; the package and vLLM need separate environments |
| Granite Docling V2 2B | `ghcr.io/astral-sh/uv:python3.12-bookworm` + pinned `vllm` wheel (`0.34.1rc1.dev394+g74fe4c1b3`) + `transformers==5.23.0` | architecture landed after vLLM 0.34.0; wheel index pinned to commit `74fe4c1b3` |
| tesseract-5, kraken PP-OCRv6, LiteParse + OCRia-nano-1, Indra OCR (v1.1, 1.2, Tiny) | `ghcr.io/astral-sh/uv:python3.12-bookworm` | CPU pipelines, no vLLM |

## Where the numbers come from

Every scorecard traces to cached raw model output plus a pinned ground-truth revision. The raw
output, the scored text and the per-page scorecard of every row are public in
[`hf://buckets/finebooks/bhl-ocr-outputs`](https://huggingface.co/buckets/finebooks/bhl-ocr-outputs),
one folder per row, with a `manifest.json` giving each row's model revision, job ids, driver
commit, versions and licence (OXR-1.0's outputs are not included; the Datalab rows carry Datalab's
licence in their folders). From that cache any score can be reproduced without re-running
inference: consolidation (`runners/consolidate_run.py`) → versioned post-processing (`runners/normalize_outputs.py`) →
one scoring pass (`runners/score_dataset.py`) → one report (`runners/leaderboard.py`), written
into the board page by `scripts/bake_leaderboard.py`. The ground truth is the IMPACT-BHL expert
transcription set, CC-BY, credited to the IMPACT Centre of Competence / BHL-Europe — see the
source dataset [`finebooks/bhl-impact-gt`](https://huggingface.co/datasets/finebooks/bhl-impact-gt).
