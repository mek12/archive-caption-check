# Data, models and licences

| Component | Source | Licence | In this repository |
|---|---|---|---|
| DGM4 | R. Shao, T. Wu, Z. Liu, CVPR 2023; <https://huggingface.co/datasets/rshaojimmy/DGM4> | Apache-2.0 on the dataset card; the news photos belong to their publishers | no photos or caption files; a few short captions in `demo/examples.json` and the report |
| SigLIP2 base patch16-256 | Google, <https://huggingface.co/google/siglip2-base-patch16-256> | Apache-2.0 | no, downloaded |
| BERT base NER | <https://huggingface.co/dslim/bert-base-NER> | MIT | no, downloaded |
| Example photos | Wikimedia Commons | CC0, public domain, CC BY or CC BY-SA, listed per file in `examples/mini/ATTRIBUTION.csv` | 52 photos, resized |
| Trained verifiers | this project, trained on DGM4 embeddings | for study and research | `models/v2/` |

Each example photo keeps its own licence, including share-alike where it applies. The descriptions in `examples/mini/rows.jsonl` come from the same Commons pages and were shortened.

Wrong names and wrong records in the examples and experiments are artificial. They say nothing about the people shown or about the publishers.
