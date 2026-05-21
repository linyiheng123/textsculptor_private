# TextSculptor: Training and Benchmarking Scene Text Editing

[![arXiv](https://img.shields.io/badge/arXiv-2605.21090-b31b1b.svg)](https://arxiv.org/abs/2605.21090)
[![Dataset](https://img.shields.io/badge/Dataset-TextSculpt--Data-yellow.svg)](https://huggingface.co/datasets/dafbgd/TextSculpt-Data)



## TODO

- [x] Release [TextSculpt-Data](https://huggingface.co/datasets/dafbgd/TextSculpt-Data).
- [ ] Release TextSculpt-Bench.
- [x] Release evaluation scripts.

## TextSculpt-Bench Format

TextSculpt-Bench provides edit instructions and original images. This repository does
not include model-specific image generation code. To evaluate a model, generate edited
images with your own pipeline and save them with the required filenames and directory
layout below.

### Benchmark Inputs

Instruction files are JSONL files under `benchmark/instructions/`:

```text
benchmark/instructions/
  step2_add.jsonl
  step2_remove.jsonl
  step2_replace.jsonl
  step2_hybrid.jsonl
```

Each line is one edit task:

```json
{
  "image_filename": "img_00008.png",
  "image_path": "benchmark/nano_poster/img_00008.png",
  "instruction": "Add four new text elements ...",
  "type": "add",
  "replace_targets": [],
  "add_targets": [{"added_text": "NEW"}],
  "remove_targets": [],
  "expected_edit_word_count": 7
}
```

Required fields:

- `image_filename`: filename that the generated result must use.
- `image_path`: path to the source image, relative to the repository root unless absolute.
- `instruction`: natural-language edit instruction.
- `type`: edit type, one of `add`, `remove`, `replace`, `hybrid`.
- `expected_edit_word_count`: expected number of edited words for text-accuracy scoring.

Target fields such as `replace_targets`, `add_targets`, and `remove_targets` provide
structured edit metadata for analysis. The evaluator primarily requires the fields
listed above.

### Expected Generated Image Structure

For a model named `<model_name>`, save generated images as:

```text
benchmark/generated/<model_name>/
  add/
    <image_filename>
  remove/
    <image_filename>
  replace/
    <image_filename>
  hybrid/
    <image_filename>
```

Every generated file must have the same `image_filename` as its corresponding JSONL
record. For example, the output for the sample above should be:

```text
benchmark/generated/<model_name>/add/img_00008.png
```

Run evaluation commands from the repository root so `image_path` values resolve
correctly. Generated images should preserve the original image size when possible; the
background metric resizes mismatched generated images to the original size before
scoring.

## Evaluation

Run VQA and background-consistency evaluation for each edit type:

```bash
model=your_model_name
edit_types=(add remove replace hybrid)

for edit_type in "${edit_types[@]}"; do
  mkdir -p benchmark/evaluations/${model}/${edit_type}

  python step4_cal_vqa_v2.py \
    --input benchmark/instructions/step2_${edit_type}.jsonl \
    --edited-dir benchmark/generated/${model}/${edit_type} \
    --output benchmark/evaluations/${model}/${edit_type}/vqa_v2.json \
    --details benchmark/evaluations/${model}/${edit_type}/vqa_v2_details.jsonl

  python step4_cal_bg_score_v2.py \
    --input benchmark/instructions/step2_${edit_type}.jsonl \
    --edited-dir benchmark/generated/${model}/${edit_type} \
    --output benchmark/evaluations/${model}/${edit_type}/bg_score_v2.json \
    --details benchmark/evaluations/${model}/${edit_type}/bg_score_v2_details.jsonl
done
```

Expected evaluation output structure:

```text
benchmark/evaluations/<model_name>/
  add/
    vqa_v2.json
    vqa_v2_details.jsonl
    bg_score_v2.json
    bg_score_v2_details.jsonl
  remove/
    ...
  replace/
    ...
  hybrid/
    ...
```

The VQA summary file contains aggregate text accuracy and visual quality scores. The
background summary file contains aggregate MSE, PSNR, and SSIM values; SSIM is used as
the background-preservation score by the overall scorer.

After all per-type evaluations finish, summarize model scores:

```bash
python step4_get_overall_score.py \
  --eval-root benchmark/evaluations \
  --instruction-dir benchmark/instructions \
  --output-txt results/model_summary.txt
```

The overall scorer expects complete `vqa_v2_details.jsonl` and
`bg_score_v2_details.jsonl` files for all four edit types. The final score is the
average of text accuracy, visual quality, and background preservation.

## Citation

If you find this project useful, please cite:

```bibtex
@article{lin2026textsculptor,
  title={TextSculptor: Training and Benchmarking Scene Text Editing},
  author={Lin, Yiheng and Jiao, Siyu and Lan, Xiaohan and Zhou, Wei and She, Qi and Yu, Fei and Chen, Heyun and Wang, Zhengwei and Chen, Jinghuan and Li, Moran and Yu, Yingchen and Feng, Zijian and Zhao, Yao and Wei, Yunchao and Zhong, Yujie},
  journal={arXiv preprint arXiv:2605.21090},
  year={2026}
}
```
