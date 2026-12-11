## Slide 1: RNN vs LSTM: sunspot forecasting
Hello. This project compares a basic RNN and an LSTM at forecasting monthly sunspot numbers.

## Slide 2: Problem and dataset
Monthly mean sunspot numbers, 1749–1983 (jbrownlee/Datasets on GitHub). Chronological 70/15/15 split, min-max scaling fitted on the training part. The past 24 months predict the next month.

## Slide 3: Models and training
SimpleRNN(32) → Dense(1) versus LSTM(32) → Dense(1). Adam (0.001), MSE loss, batch 64, up to 60 epochs with early stopping.

## Slide 4: Results
In the main run the RNN had the lower test error (13.25 MAE, naive baseline 14.61). Lower mean error over 3 seeds by window: 12 months: RNN, 24 months: RNN, 48 months: RNN.

## Slide 5: Predictions
This chart shows actual values and both models' predictions on the test months.

## Slide 6: Window study
This chart shows test error for windows of 12, 24 and 48 months, averaged over three seeds.

## Slide 7: Conclusion
In the main run the RNN had the lower test error (13.25 MAE, naive baseline 14.61). Lower mean error over 3 seeds by window: 12 months: RNN, 24 months: RNN, 48 months: RNN. Thank you for watching.