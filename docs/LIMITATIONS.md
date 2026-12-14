# Limitations and governance considerations

1. **Approved-loan selection bias.** The data contain issued loans only. Outcomes for rejected
   applicants are not observed, so performance on the full applicant population, and the
   counterfactual value of approving someone the incumbent rejected, cannot be identified from
   this dataset. All policy results apply to the incumbent-approved population.
2. **Simulation, not measured impact.** Dollar values are offline simulations on historical
   outcomes under assumed economics. They are not causal estimates of deploying the policy.
   They ignore applicant behaviour, competition and changes in who applies.
3. **Assumed, flat-priced economics.** Margin, EAD, LGD, pre-default income, operating and
   review costs are assumptions. Pricing is flat because the incumbent's risk-based rate is
   excluded, which makes approve-all look unprofitable. Funding cost, time value, capital and
   prepayment timing are simplified into the margin. The sensitivity analysis shows the
   direction of results is robust while their size is not.
4. **Outcome definition, censoring and loan term.** The target is final resolution
   (charged off vs fully paid, as defined by the dataset curators), not a fixed horizon. The
   snapshot date is inferred, not published. Vintages after 2015-12 are excluded as immature.
   The file has **no loan-term field**, so the maturity rule and the 36-month embargo are
   sufficient only for 36-month loans:
   - any 60-month test loans appear only if resolved early, so the test population is not
     fully eligible and test metrics may be biased;
   - development labels of any 60-month loans issued from 2010-11 onwards were not observable
     at test start;
   - late-term delinquencies in the test window may not yet have been charged off.

   None of these effects can be quantified without term data.
5. **Strict as-of design reduces training data.** Respecting outcome observability leaves
   77,187 development loans from 2007–2012 to predict 2015. The leakage ablation shows a looser
   design would look better but would not be achievable in practice.
6. **Calibration drift.** The validation-period calibration under-predicts the 2015 default
   rate by 2.8 points. The backtest shows drift in both directions. Production use would need
   monitoring and recalibration rules.
7. **Fairness.** There are no protected attributes, so disparate impact is unmeasured.
   Geography is excluded as a precaution against proxy risk, but state approval rates still
   differ (min/max ratio
   0.70). This project does not establish fair-lending compliance.
8. **Reason codes.** These are counterfactual explanations relative to a typical applicant
   (training median or mode). They state the applicant's actual position, but can still cite
   a factor whose effect is non-monotone (for example, a below-typical value that raises risk).
   They have not been validated as adverse-action reasons.
9. **Manual review.** Reviewer decisions cannot be observed. Results are reported for bounding
   scenarios, which differ by $115–$261 per application.
10. **Historical US context.** The 2007–2018 US marketplace-lending population, product and
    macroeconomy are not representative of current markets or other countries, including
    Indian lenders.
11. **Statistical uncertainty.** Bootstrap intervals resample loans and ignore shared
    macroeconomic shocks within a period. Uncertainty about performance in a *different*
    period is larger, as the backtest spread shows.
12. **Operational status.** There is no live lending integration, real-time service,
    monitoring stack or case-management workflow. Model files are pickles: load only bundles
    you produced (integrity is checked by SHA-256).

Do not use this model to make real credit decisions.
