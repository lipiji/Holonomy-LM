# Holonomy-LM V6.2 Scaling Law Showdown (`base`, Strictly Document-Disjoint)

- **Data Audit**: `exact_doc_overlap = 0` | `train_docs = 622578` | `val_docs = 11620` | `train_sha256 = 00cd54e54e22b582...`

| Arch | Params | tok/s | VRAM (MB) | ID L=512 | ID L=1024 | ID L=2048 | ID L=4096 | OOD L=8192 | Wiki L=1024 | Wiki L=4096 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `holonomy_v62` | 135,955,560 | 33,978 | 8696 | 28.228 | 30.521 | 32.148 | 27.548 | 31.664 | 45.99 | 54.51 |
| `deltanet_hybrid` | 136,340,832 | 41,163 | 8390 | 28.448 | 30.683 | 32.274 | 27.543 | 31.787 | 46.11 | 54.32 |
| `llama_rope` | 135,973,632 | 54,030 | 7421 | 29.314 | 31.574 | 64.524 | 153.414 | 325.156 | 47.30 | 278.31 |
