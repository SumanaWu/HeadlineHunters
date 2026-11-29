# Frozen v5 A public snapshot

The released v6 classifier adapted the v5 BERT tail using a fixed, publisher-balanced sample from the frozen A Train pool. It inherited the team v5 compact title index. The corpus supplies URL-derived headline text and source labels. Publisher and format metadata serve stratification and reporting. The official evaluator passes only its cleaned URL-tail headline to the model.

The pinned revision is `d909f72f7e88fc10b9518d24953684f85a4b5838`. For the local release verification command, place the pinned `dev.csv` and `audit.csv` together in a directory. The verifier checks their SHA-256 values against [manifest.json](manifest.json). Both are 10,000-row historical evaluation cohorts. [Pinned public snapshot](https://huggingface.co/datasets/SumanaWu/headlinehunters-cis5190-news-source-fall2026/tree/d909f72f7e88fc10b9518d24953684f85a4b5838)

The original split isolates normalized duplicates and connected near-duplicate groups based on word bags or shared contiguous five-word spans. Zero index hits were observed on Dev and Audit. The article probe in the paired results is an A Train diagnostic with deliberate index exposure. It measures behavior under a known workload.
