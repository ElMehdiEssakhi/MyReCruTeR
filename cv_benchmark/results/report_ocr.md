# Rapport : ocr

24 CV, 108 mesures.

## Classement global (trié par field_recall)

| approach   |   field_recall |   field_recall_fuzzy |   token_f1 |   cer |   exp_order |   time_s |
|:-----------|---------------:|---------------------:|-----------:|------:|------------:|---------:|
| rapidocr   |          0.988 |                0.996 |      0.91  | 0.186 |           1 |    5.986 |
| tesseract  |          0.866 |                0.883 |      0.864 | 0.231 |           1 |    2.947 |
| easyocr    |          0.786 |                0.878 |      0.787 | 0.214 |           1 |   32.458 |

## Par type de PDF

| approach   |   ('cer', 'scan_heavy') |   ('cer', 'scan_light') |   ('field_recall', 'scan_heavy') |   ('field_recall', 'scan_light') |
|:-----------|------------------------:|------------------------:|---------------------------------:|---------------------------------:|
| easyocr    |                   0.254 |                   0.178 |                            0.606 |                            0.948 |
| rapidocr   |                   0.201 |                   0.172 |                            0.989 |                            0.987 |
| tesseract  |                   0.256 |                   0.208 |                            0.74  |                            0.979 |

## field_recall : approche x mise en page

| approach   |   one_column / scan_heavy |   one_column / scan_light |   sidebar / scan_heavy |   sidebar / scan_light |   table / scan_heavy |   table / scan_light |
|:-----------|--------------------------:|--------------------------:|-----------------------:|-----------------------:|---------------------:|---------------------:|
| easyocr    |                     0.778 |                     0.941 |                  0.557 |                  0.962 |                0.511 |                0.943 |
| rapidocr   |                     1     |                     0.989 |                  0.992 |                  0.994 |                0.976 |                0.977 |
| tesseract  |                     0.87  |                     0.968 |                  0.489 |                  0.981 |                0.882 |                0.991 |

## field_recall_fuzzy : approche x mise en page

| approach   |   one_column / scan_heavy |   one_column / scan_light |   sidebar / scan_heavy |   sidebar / scan_light |   table / scan_heavy |   table / scan_light |
|:-----------|--------------------------:|--------------------------:|-----------------------:|-----------------------:|---------------------:|---------------------:|
| easyocr    |                     0.874 |                     0.994 |                  0.703 |                  1     |                0.676 |                 1    |
| rapidocr   |                     1     |                     1     |                  0.992 |                  1     |                0.994 |                 0.99 |
| tesseract  |                     0.942 |                     0.978 |                  0.489 |                  0.981 |                0.904 |                 1    |

## token_f1 : approche x mise en page

| approach   |   one_column / scan_heavy |   one_column / scan_light |   sidebar / scan_heavy |   sidebar / scan_light |   table / scan_heavy |   table / scan_light |
|:-----------|--------------------------:|--------------------------:|-----------------------:|-----------------------:|---------------------:|---------------------:|
| easyocr    |                     0.755 |                     0.879 |                  0.685 |                  0.9   |                0.583 |                0.898 |
| rapidocr   |                     0.926 |                     0.918 |                  0.906 |                  0.922 |                0.889 |                0.898 |
| tesseract  |                     0.857 |                     0.897 |                  0.765 |                  0.892 |                0.859 |                0.91  |

## cer : approche x mise en page

| approach   |   one_column / scan_heavy |   one_column / scan_light |   sidebar / scan_heavy |   sidebar / scan_light |   table / scan_heavy |   table / scan_light |
|:-----------|--------------------------:|--------------------------:|-----------------------:|-----------------------:|---------------------:|---------------------:|
| easyocr    |                     0.119 |                     0.087 |                  0.314 |                  0.263 |                0.305 |                0.199 |
| rapidocr   |                     0.085 |                     0.08  |                  0.267 |                  0.26  |                0.231 |                0.191 |
| tesseract  |                     0.16  |                     0.099 |                  0.362 |                  0.304 |                0.23  |                0.239 |

## exp_order : approche x mise en page

| approach   |   one_column / scan_heavy |   one_column / scan_light |   sidebar / scan_heavy |   sidebar / scan_light |   table / scan_heavy |   table / scan_light |
|:-----------|--------------------------:|--------------------------:|-----------------------:|-----------------------:|---------------------:|---------------------:|
| easyocr    |                         1 |                         1 |                    nan |                      1 |                    1 |                    1 |
| rapidocr   |                         1 |                         1 |                      1 |                      1 |                    1 |                    1 |
| tesseract  |                         1 |                         1 |                    nan |                      1 |                    1 |                    1 |

## time_s : approche x mise en page

| approach   |   one_column / scan_heavy |   one_column / scan_light |   sidebar / scan_heavy |   sidebar / scan_light |   table / scan_heavy |   table / scan_light |
|:-----------|--------------------------:|--------------------------:|-----------------------:|-----------------------:|---------------------:|---------------------:|
| easyocr    |                    31.372 |                    31.095 |                 30.408 |                 31.451 |               34.538 |               35.929 |
| rapidocr   |                     5.614 |                     5.927 |                  5.85  |                  5.984 |                6.08  |                6.412 |
| tesseract  |                     3.014 |                     2.963 |                  2.775 |                  3.028 |                2.938 |                2.97  |
