# Rapport : classic

30 CV, 360 mesures.

## Classement global (trié par field_recall)

| approach   |   field_recall |   field_recall_fuzzy |   token_f1 |   cer |   exp_order |   time_s |
|:-----------|---------------:|---------------------:|-----------:|------:|------------:|---------:|
| pdfminer   |              1 |                    1 |      0.923 | 0.219 |           1 |    0.124 |
| pdfplumber |              1 |                    1 |      0.923 | 0.193 |           1 |    0.164 |
| pymupdf    |              1 |                    1 |      0.923 | 0.193 |           1 |    0.006 |
| pypdf      |              1 |                    1 |      0.923 | 0.213 |           1 |    0.085 |

## Par type de PDF

| approach   |   ('cer', 'native') |   ('field_recall', 'native') |
|:-----------|--------------------:|-----------------------------:|
| pdfminer   |               0.219 |                            1 |
| pdfplumber |               0.193 |                            1 |
| pymupdf    |               0.193 |                            1 |
| pypdf      |               0.213 |                            1 |

## field_recall : approche x mise en page

| approach   |   one_column / native |   sidebar / native |   table / native |
|:-----------|----------------------:|-------------------:|-----------------:|
| pdfminer   |                     1 |                  1 |                1 |
| pdfplumber |                     1 |                  1 |                1 |
| pymupdf    |                     1 |                  1 |                1 |
| pypdf      |                     1 |                  1 |                1 |

## field_recall_fuzzy : approche x mise en page

| approach   |   one_column / native |   sidebar / native |   table / native |
|:-----------|----------------------:|-------------------:|-----------------:|
| pdfminer   |                     1 |                  1 |                1 |
| pdfplumber |                     1 |                  1 |                1 |
| pymupdf    |                     1 |                  1 |                1 |
| pypdf      |                     1 |                  1 |                1 |

## token_f1 : approche x mise en page

| approach   |   one_column / native |   sidebar / native |   table / native |
|:-----------|----------------------:|-------------------:|-----------------:|
| pdfminer   |                 0.933 |              0.911 |            0.925 |
| pdfplumber |                 0.933 |              0.911 |            0.925 |
| pymupdf    |                 0.933 |              0.911 |            0.925 |
| pypdf      |                 0.933 |              0.911 |            0.925 |

## cer : approche x mise en page

| approach   |   one_column / native |   sidebar / native |   table / native |
|:-----------|----------------------:|-------------------:|-----------------:|
| pdfminer   |                 0.083 |              0.302 |            0.273 |
| pdfplumber |                 0.083 |              0.285 |            0.21  |
| pymupdf    |                 0.083 |              0.285 |            0.21  |
| pypdf      |                 0.083 |              0.342 |            0.215 |

## exp_order : approche x mise en page

| approach   |   one_column / native |   sidebar / native |   table / native |
|:-----------|----------------------:|-------------------:|-----------------:|
| pdfminer   |                     1 |                  1 |                1 |
| pdfplumber |                     1 |                  1 |                1 |
| pymupdf    |                     1 |                  1 |                1 |
| pypdf      |                     1 |                  1 |                1 |

## time_s : approche x mise en page

| approach   |   one_column / native |   sidebar / native |   table / native |
|:-----------|----------------------:|-------------------:|-----------------:|
| pdfminer   |                 0.112 |              0.115 |            0.144 |
| pdfplumber |                 0.159 |              0.157 |            0.175 |
| pymupdf    |                 0.008 |              0.005 |            0.005 |
| pypdf      |                 0.094 |              0.078 |            0.085 |
