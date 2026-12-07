# CV Parser Benchmark — Labeling Guideline

## 1. Objective
Evaluate the accuracy and robustness of the CV parsing pipeline using real CVs and independently verified reference annotations (gold JSON).

## 2. Annotation fields
For each CV, annotate:

- **Personal information:** name, title, contact details.
- **Professional experiences:** role, company, period, description, technologies.
- **Education:** degree, institution, period.
- **Projects:** name, description, technologies.
- **Skills:** programming languages, technical skills, frameworks and tools.
- **Languages:** language and proficiency.

## 3. Annotation rules
1. Use the original CV as the source of truth.
2. Do not invent missing information.
3. Preserve the original meaning and wording.
4. Represent missing fields as `null` or empty lists, consistently.
5. Verify every annotation manually against the original CV.
6. Do not use pipeline output as the source for gold annotations.

## 4. Text quality
Assign one quality label to each extracted CV:

- `ok`: text is readable and usable, even if minor layout or ordering imperfections exist.
- `broken`: significant corruption, missing content or extraction errors make the text unreliable.

Record layout issues separately.

## 5. Dataset split
- Development set: approximately 40%.
- Holdout set: approximately 60%.

The holdout set must not be used for tuning or development decisions.

## 6. Evaluation
Compare extracted information against the verified gold JSON. Report field-level precision, recall and F1 where applicable, along with extraction errors and routing performance.

## 7. Important restrictions
- Original CV files must remain unchanged.
- Personal information must be anonymized where appropriate.
- Obtain an appropriate legal basis and authorization before processing personal CV data.
- Stress-test CVs are used for robustness testing, not gold-standard accuracy evaluation.