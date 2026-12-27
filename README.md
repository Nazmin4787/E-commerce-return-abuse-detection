# E-commerce Return and Refund Abuse Detection

## Live Demo
[Open the app](https://e-commerce-return-abuse-detection-cznbmm4xgp3ffeazbfvqte.streamlit.app/)

## Problem Statement
An e-commerce company gets many return and refund requests. Most are genuine, but some are fraud, wardrobing (use and return) or policy abuse. Checking every request by hand is slow. Trusting every request loses money, and doubting genuine customers hurts trust.

## Objective
- Identify the type of each request: Legitimate, Policy Abuser, Fraudulent Return or Wardrobing.
- Suggest a safe next step and show the main reasons.
- Keep a person in charge of any rejection.

## What We Did and How
| Step | How |
|---|---|
| Explored data | 60,000 requests (about 70% genuine), with charts and data checks |
| Cleaned data | Rule-based fills; remaining blanks handled inside the model pipeline |
| Made features | Refund ratio, fast or late return, invalid tracking and more |
| Split data | 42,000 training, 9,000 validation, 9,000 test |
| Compared models | Logistic Regression, Decision Tree, Random Forest, Gradient Boosting with 5-fold cross-validation |
| Chose model | Random Forest (300 trees) |
| Explained decisions | SHAP |
| Built app | Streamlit: single request check and bulk CSV upload |

## Risk Levels
| Level | Rule |
|---|---|
| Manual Investigation | Fraud chance 50% or more |
| Auto-Approve | Otherwise, Legitimate chance 90% or more |
| Soft Verification | All other requests |

## Results
- **Test data:** macro-F1 0.9986, 5 mistakes in 9,000 rows, no abuse case auto-approved.
- **Stress test (500 made-up noisy rows):** macro-F1 0.878. All fraud was caught, but Policy Abuse was often confused with other types.

## How to Run
```
pip install -r requirements.txt
python -m streamlit run app.py
```

## Main Files
| File | Purpose |
|---|---|
| `app.py` | Streamlit app |
| `predict.py` | Predictions, risk levels and reasons |
| `features.py` | New features |
| `readable.py` | Reasons in simple words |
| `return_abuse_model.joblib` | Saved model (scikit-learn 1.6.1) |
| `return_refund_detection_final.ipynb` | Full analysis and training |

## Limitations and Next Steps
- The data has very clear patterns, so real-world results may be lower.
- Test on newer and real orders.
- Confirm that every input is known before the refund decision.
- The model only gives advice. A person makes the final decision.

## Future Scope
- **Time-based testing:** train on older orders and test on newer ones.
- **Investigator queue:** save each finding and use it to improve the model.
- **Priority ranking:** show high fraud chance and high refund amount cases first.
- **Probability calibration:** check how far the confidence values can be trusted.
- **Monitoring:** watch for changes in incoming data and retrain when needed.
- **API integration:** connect the model to the store's return system.
- **Fairness checks:** make sure features such as age do not treat customer groups unfairly.

