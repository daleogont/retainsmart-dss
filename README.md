# RetainSmartDSS

Decision support dashboard for customer retention (Decision Support Systems, UE, Winter Semester 2026/27).

Given a retention budget, the app picks which customers to target with a 0/1 knapsack optimiser and compares it with three simple rules (highest risk, highest value, random), including a Monte Carlo risk check.

## Team
- **Elif Sıla Okutucu**: Contact Person & Team Lead
- **Daniil Hontar**: Technical Lead
- **Goutham Kumar Bairoju**: Decision Modelling & Evaluation
- **Nisarga Bhaktharalli Muniraju**: Research & Documentation

- `app.py`: Streamlit dashboard
- `retention_knapsack.py`: decision model (net benefit, knapsack optimiser, strategy comparison)
- `churn_probabilities.csv`: out-of-fold churn probabilities (Random Forest, 5-fold CV) for the 7,043 customers of the IBM Telco Customer Churn dataset

Run locally:

```
pip install -r requirements.txt
streamlit run app.py
```

Economic parameters are illustrative assumptions, not estimated from the data.

Team: Elif Sila Okutucu, Nisarga Gowda, Goutham Kumar, Daniil Hontar
