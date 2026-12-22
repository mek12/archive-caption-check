# Use of AI tools

**Tool:** Claude (Anthropic, Claude Opus 5.5 and 5.6 in the Claude Code desktop app), 12 to 22 December 2026.

**What it did**
- searched for related work and checked titles, authors and abstracts on arXiv; the report states which papers were opened in full text
- developed the archive-based design and the training method together with the author, from the author's starting idea
- wrote the code, the demo, the run scripts and the repository documents
- checked the code on small samples and ran the demo on the author's laptop
- analysed the saved results, including the review of 60 random errors
- drafted the report and produced its tables and figures from the result files

**What the author did**
- brought the starting idea: a multimodal model that checks whether a news text and its photo fit together, with a demo that runs on a laptop
- chose the problem area, the data source, the language and the constraints, and decided at each step how to continue
- ran all training and the main evaluation on the university server; the AI tool had no access to it
- is responsible for checking the sources, understanding the method and defending the results

No result in the report was estimated by the AI tool. The result tables, figures and most quoted results are recreated from the saved result files by `scripts/make_report_assets.py`. Some descriptive numbers were typed into the text: dataset and split sizes, training settings, training times and epochs (from `results/training_log.txt`), and counts from the error review.
