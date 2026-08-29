# Data

The corpora are hosted on Hugging Face, not in this repository.

## Released corpora

| Level | Hugging Face | Train / Val / Test |
|---|---|---|
| Sentence | [`Violet-yo/Chinese-Braille-Dataset-Full-Tone`](https://huggingface.co/datasets/Violet-yo/Chinese-Braille-Dataset-Full-Tone) | 376,846 / 56,258 / 59,908 |
| Passage | [`Violet-yo/Passage-Chinese-Braille-Dataset-Full-Tone`](https://huggingface.co/datasets/Violet-yo/Passage-Chinese-Braille-Dataset-Full-Tone) | 17,592 / 2,199 / 2,199 |

These are the full-tone (r=100) sources reported in Table 1 and Appendix Table 6.
Both carry `braille_text` and `chinese_text` columns.

## Training-ready form

Training reads LLaMA-Factory ShareGPT JSONL from `data/cleaned_2345_v3/`, registered in
`data/cleaned_2345_v3/dataset_info.json`. That directory holds the tone-reduction ladder
derived from the full-tone sources above:

```
data/cleaned_2345_v3/
├── dataset_info.json
├── stage2_sentence_train_br2zh_r100_{train,val}.jsonl      Stage 1 (S1)
├── stage3_passage_train_br2zh_r100_{train,val}.jsonl       Stage 2 (S2)
├── stage3_passage_train_br2zh_r100_test_r10.jsonl          test set for the headline number
├── stage4_passage_train_br2zh_mix_separate/
│   └── stage4_passage_train_br2zh_mix_r{100..10}_{train,val}.jsonl   Stage 3 (S3) ladder
└── stage4_passage_train_br2zh_r10_{train,val}.jsonl        Stage 4 (S4)
```

## Tone-reduction scripts

The `*.py` scripts here implement the tone-deletion operator from the paper (Method,
"Tone Marker Deletion Operator"). Each tone marker is deleted independently at random with
probability `1 - r/100`, under a fixed seed (42), so the ladder is reproducible. Tones
following sentence-final punctuation and all characters inside number sequences (after `⠼`)
are preserved.

| Script | Produces |
|---|---|
| `removeToneTrainSentence_10pc.py` | sentence-level, r=10 |
| `removeToneTrainPassage_10pc.py` | passage-level, r=10 |
| `removeToneTrain_100pc_20pc.py` | mixed-ratio curriculum set (r=100 down to r=20) |
| `removeToneSeperate_100pc_10pc.py` | ten separate eval sets, r=100 down to r=10 |
| `batch_remove_tone_passage.py` | r=10 versions of all passage splits at once |

## Word spacing

Braille word division uses U+2800 BRAILLE PATTERN BLANK, not an ASCII space.
The sentence-level corpus (S1) is word-divided. The passage-level corpora (S2, S3, S4)
are a single unbroken cell run with no word division.

## License

The corpora are released under CC BY-NC-SA 4.0 (see `../LICENSE-DATA`), for
non-commercial research use.
