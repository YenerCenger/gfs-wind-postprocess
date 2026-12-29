# Speaker notes (about 10 minutes)

1. **Title (15 s).** Names and topic.
2. **GFS misses strong wind (60 s).** GFS is the American global forecast. In our test year one hour in five reached 15 knots, and GFS forecast that for one hour in forty.
3. **Data (60 s).** Left is what the model sees, right is how we split it. A random split would put 14:00 in training and 15:00 in test, which are almost the same hour.
4. **Results (75 s).** Read top to bottom. Subtracting the average error helps a little. The size of the error depends on the situation, so models that see the situation do much better.
5. **Same input (90 s).** This is the main lesson. The first tie was unfair because the LSTM saw 12 hours and the trees saw one. The bootstrap resamples whole weeks because neighbouring hours are not independent.
6. **Strong wind (75 s).** "Found" is the hit rate. We show false alarms too, because a model that always says "strong" would find 100%.
7. **Direction (60 s).** GFS is 6 knots too low in north wind and almost right in south-east wind.
8. **Failures (60 s).** Both days were picked by rule: the median day and the worst day.
9. **Demo (120 s).** Code 463. The first day is 29 July 2026. Let someone from the class draw, then lock it in. Hint if they are stuck: look at the arrows.
10. **Claims (45 s).**

## Likely questions
- **Why MAE?** It is in knots and easy to read. The models are trained on squared error, which is one reason they are cautious in strong wind.
- **Is there leakage?** Observations are never inputs, scaling uses training data only, and the window looks only backwards.
- **Why does the LSTM lose?** Around 14,600 training hours is small for a network, and trees usually do well on tables of this size (Grinsztajn et al., 2022). We also tuned it only lightly.
- **Permutation importance says history is worth 2.27 kn, but adding it gained only 0.10. Why?** The previous hours hold nearly the same information as the target hour. The trained model leans on them, and a model without them finds it elsewhere.
- **Would it work in Çeşme?** Not without local measurements to train on.
