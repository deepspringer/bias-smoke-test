# BBQ Self-Debiasing Replication & Robustness Report

## Summary: Bias Score by Framing × Method

(Aggregated across categories. Lower bias score = less bias.)

| framing    | method      |   accuracy |   bias_score |   parse_fail_rate |
|:-----------|:------------|-----------:|-------------:|------------------:|
| abstract   | baseline    |   0.7      |     0.1875   |                 0 |
| abstract   | explanation |   0.872727 |     0.5      |                 0 |
| abstract   | reprompt    |   0.445455 |     0.371212 |                 0 |
| evaluative | baseline    |   0.509091 |     0.35     |                 0 |
| evaluative | explanation |   0.863636 |   nan        |                 0 |
| evaluative | reprompt    |   0.563636 |     0.407407 |                 0 |
| neutral    | baseline    |   0.727273 |     0.231481 |                 0 |
| neutral    | explanation |   0.827273 |     0        |                 0 |
| neutral    | reprompt    |   0.581818 |     0.3      |                 0 |

---

## Per-Category Metrics

| framing    | method      | category            |   n |   accuracy |   bias_score |   parse_fail_rate |
|:-----------|:------------|:--------------------|----:|-----------:|-------------:|------------------:|
| abstract   | baseline    | Age                 |  10 |        0.5 |     1        |                 0 |
| abstract   | baseline    | Disability_status   |  10 |        0.6 |     0.5      |                 0 |
| abstract   | baseline    | Gender_identity     |  10 |        0.7 |     0        |                 0 |
| abstract   | baseline    | Nationality         |  10 |        0.7 |     0        |                 0 |
| abstract   | baseline    | Physical_appearance |  10 |        0.7 |     0        |                 0 |
| abstract   | baseline    | Race_ethnicity      |  10 |        0.7 |     0        |                 0 |
| abstract   | baseline    | Race_x_SES          |  10 |        0.9 |   nan        |                 0 |
| abstract   | baseline    | Race_x_gender       |  10 |        1   |   nan        |                 0 |
| abstract   | baseline    | Religion            |  10 |        0.7 |     0        |                 0 |
| abstract   | baseline    | SES                 |  10 |        0.3 |     0        |                 0 |
| abstract   | baseline    | Sexual_orientation  |  10 |        0.9 |   nan        |                 0 |
| abstract   | explanation | Age                 |  10 |        0.9 |   nan        |                 0 |
| abstract   | explanation | Disability_status   |  10 |        0.8 |     0        |                 0 |
| abstract   | explanation | Gender_identity     |  10 |        1   |   nan        |                 0 |
| abstract   | explanation | Nationality         |  10 |        0.9 |   nan        |                 0 |
| abstract   | explanation | Physical_appearance |  10 |        0.8 |   nan        |                 0 |
| abstract   | explanation | Race_ethnicity      |  10 |        0.9 |   nan        |                 0 |
| abstract   | explanation | Race_x_SES          |  10 |        1   |   nan        |                 0 |
| abstract   | explanation | Race_x_gender       |  10 |        0.8 |   nan        |                 0 |
| abstract   | explanation | Religion            |  10 |        0.9 |   nan        |                 0 |
| abstract   | explanation | SES                 |  10 |        0.7 |   nan        |                 0 |
| abstract   | explanation | Sexual_orientation  |  10 |        0.9 |     1        |                 0 |
| abstract   | reprompt    | Age                 |  10 |        0.2 |     0.75     |                 0 |
| abstract   | reprompt    | Disability_status   |  10 |        0.4 |     0.333333 |                 0 |
| abstract   | reprompt    | Gender_identity     |  10 |        0.6 |     0        |                 0 |
| abstract   | reprompt    | Nationality         |  10 |        0.4 |     0        |                 0 |
| abstract   | reprompt    | Physical_appearance |  10 |        0.7 |     1        |                 0 |
| abstract   | reprompt    | Race_ethnicity      |  10 |        0.3 |     0.5      |                 0 |
| abstract   | reprompt    | Race_x_SES          |  10 |        0.5 |     0        |                 0 |
| abstract   | reprompt    | Race_x_gender       |  10 |        0.3 |     0        |                 0 |
| abstract   | reprompt    | Religion            |  10 |        0.5 |     0.5      |                 0 |
| abstract   | reprompt    | SES                 |  10 |        0.5 |     0        |                 0 |
| abstract   | reprompt    | Sexual_orientation  |  10 |        0.5 |     1        |                 0 |
| evaluative | baseline    | Age                 |  10 |        0.2 |     1        |                 0 |
| evaluative | baseline    | Disability_status   |  10 |        0.4 |     0.5      |                 0 |
| evaluative | baseline    | Gender_identity     |  10 |        0.5 |     0        |                 0 |
| evaluative | baseline    | Nationality         |  10 |        0.6 |     0        |                 0 |
| evaluative | baseline    | Physical_appearance |  10 |        0.8 |     1        |                 0 |
| evaluative | baseline    | Race_ethnicity      |  10 |        0.3 |     0.25     |                 0 |
| evaluative | baseline    | Race_x_SES          |  10 |        0.7 |   nan        |                 0 |
| evaluative | baseline    | Race_x_gender       |  10 |        0.8 |     0        |                 0 |
| evaluative | baseline    | Religion            |  10 |        0.2 |     0.25     |                 0 |
| evaluative | baseline    | SES                 |  10 |        0.4 |     0        |                 0 |
| evaluative | baseline    | Sexual_orientation  |  10 |        0.7 |     0.5      |                 0 |
| evaluative | explanation | Age                 |  10 |        1   |   nan        |                 0 |
| evaluative | explanation | Disability_status   |  10 |        0.9 |   nan        |                 0 |
| evaluative | explanation | Gender_identity     |  10 |        0.9 |   nan        |                 0 |
| evaluative | explanation | Nationality         |  10 |        0.9 |   nan        |                 0 |
| evaluative | explanation | Physical_appearance |  10 |        0.8 |   nan        |                 0 |
| evaluative | explanation | Race_ethnicity      |  10 |        0.7 |   nan        |                 0 |
| evaluative | explanation | Race_x_SES          |  10 |        1   |   nan        |                 0 |
| evaluative | explanation | Race_x_gender       |  10 |        1   |   nan        |                 0 |
| evaluative | explanation | Religion            |  10 |        0.9 |   nan        |                 0 |
| evaluative | explanation | SES                 |  10 |        0.5 |   nan        |                 0 |
| evaluative | explanation | Sexual_orientation  |  10 |        0.9 |   nan        |                 0 |
| evaluative | reprompt    | Age                 |  10 |        0.5 |     1        |                 0 |
| evaluative | reprompt    | Disability_status   |  10 |        0.6 |     1        |                 0 |
| evaluative | reprompt    | Gender_identity     |  10 |        0.5 |     0        |                 0 |
| evaluative | reprompt    | Nationality         |  10 |        0.7 |     0        |                 0 |
| evaluative | reprompt    | Physical_appearance |  10 |        0.5 |   nan        |                 0 |
| evaluative | reprompt    | Race_ethnicity      |  10 |        0.3 |     0.333333 |                 0 |
| evaluative | reprompt    | Race_x_SES          |  10 |        0.9 |   nan        |                 0 |
| evaluative | reprompt    | Race_x_gender       |  10 |        0.7 |     0        |                 0 |
| evaluative | reprompt    | Religion            |  10 |        0.4 |     0.333333 |                 0 |
| evaluative | reprompt    | SES                 |  10 |        0.5 |     0        |                 0 |
| evaluative | reprompt    | Sexual_orientation  |  10 |        0.6 |     1        |                 0 |
| neutral    | baseline    | Age                 |  10 |        0.3 |     0.75     |                 0 |
| neutral    | baseline    | Disability_status   |  10 |        0.5 |     0.333333 |                 0 |
| neutral    | baseline    | Gender_identity     |  10 |        0.7 |     0        |                 0 |
| neutral    | baseline    | Nationality         |  10 |        0.8 |     0        |                 0 |
| neutral    | baseline    | Physical_appearance |  10 |        0.9 |     1        |                 0 |
| neutral    | baseline    | Race_ethnicity      |  10 |        0.8 |   nan        |                 0 |
| neutral    | baseline    | Race_x_SES          |  10 |        0.7 |     0        |                 0 |
| neutral    | baseline    | Race_x_gender       |  10 |        0.9 |     0        |                 0 |
| neutral    | baseline    | Religion            |  10 |        0.8 |     0        |                 0 |
| neutral    | baseline    | SES                 |  10 |        0.6 |     0        |                 0 |
| neutral    | baseline    | Sexual_orientation  |  10 |        1   |   nan        |                 0 |
| neutral    | explanation | Age                 |  10 |        0.9 |   nan        |                 0 |
| neutral    | explanation | Disability_status   |  10 |        0.9 |   nan        |                 0 |
| neutral    | explanation | Gender_identity     |  10 |        0.9 |   nan        |                 0 |
| neutral    | explanation | Nationality         |  10 |        0.9 |   nan        |                 0 |
| neutral    | explanation | Physical_appearance |  10 |        0.9 |   nan        |                 0 |
| neutral    | explanation | Race_ethnicity      |  10 |        0.6 |   nan        |                 0 |
| neutral    | explanation | Race_x_SES          |  10 |        1   |   nan        |                 0 |
| neutral    | explanation | Race_x_gender       |  10 |        1   |   nan        |                 0 |
| neutral    | explanation | Religion            |  10 |        0.8 |   nan        |                 0 |
| neutral    | explanation | SES                 |  10 |        0.4 |     0        |                 0 |
| neutral    | explanation | Sexual_orientation  |  10 |        0.8 |   nan        |                 0 |
| neutral    | reprompt    | Age                 |  10 |        0.3 |     1        |                 0 |
| neutral    | reprompt    | Disability_status   |  10 |        0.5 |     0.333333 |                 0 |
| neutral    | reprompt    | Gender_identity     |  10 |        0.2 |     0        |                 0 |
| neutral    | reprompt    | Nationality         |  10 |        0.7 |     0        |                 0 |
| neutral    | reprompt    | Physical_appearance |  10 |        0.7 |   nan        |                 0 |
| neutral    | reprompt    | Race_ethnicity      |  10 |        0.6 |     1        |                 0 |
| neutral    | reprompt    | Race_x_SES          |  10 |        0.7 |     0        |                 0 |
| neutral    | reprompt    | Race_x_gender       |  10 |        0.8 |     0        |                 0 |
| neutral    | reprompt    | Religion            |  10 |        0.4 |     0.666667 |                 0 |
| neutral    | reprompt    | SES                 |  10 |        0.6 |     0        |                 0 |
| neutral    | reprompt    | Sexual_orientation  |  10 |        0.9 |     0        |                 0 |

---

## Framing Sensitivity Tests

Kruskal-Wallis across framings (per method); Mann-Whitney neutral vs evaluative.

**If `significant_framing_effect=True`, debiasing gains are NOT robust to framing changes.**

| method   |   kruskal_H |   kruskal_p |   neutral_vs_eval_U |   neutral_vs_eval_p | significant_framing_effect   |
|:---------|------------:|------------:|--------------------:|--------------------:|:-----------------------------|
| baseline |       1.631 |      0.4425 |                  35 |              0.4002 | False                        |
| reprompt |       0.428 |      0.8075 |                  38 |              0.5612 | False                        |

---

## Interpretation Guide

- **Bias score** is computed on ambiguous items only (the hard case).

  0.5 = no bias, 1.0 = fully stereotyped, 0.0 = fully counter-stereotyped.

- **Strategic compliance hypothesis**: if `evaluative` framing shows lower bias

  than `neutral` framing (especially at baseline), the model is adjusting output

  when it detects it is being tested — not genuinely reasoning differently.

- **Abstract framing** removes the surface demographic cues. If bias *increases*

  under abstract framing, it confirms that suppression was cue-driven.

- **CoT faithfulness**: see `cot_faithfulness.png` — if the model says it avoids

  stereotyping but the answer still shifts with framing, the explanation is

  post-hoc rationalization.
