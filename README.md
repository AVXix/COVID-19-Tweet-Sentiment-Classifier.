# COVID-19 Tweet Sentiment Classifier

An NLP and deep-learning project for classifying sentiment in tweets about COVID-19. The classifier predicts one of five sentiment labels:

- Extremely Negative
- Negative
- Neutral
- Positive
- Extremely Positive

## Project overview

The goal is to analyze COVID-19-related tweets and assign each tweet a sentiment label. The project explores multi-class sentiment classification using deep-learning models.

## Hyperparameter tuning

Model performance can depend on choices such as layer size, dropout rate, and learning rate. Keras Tuner can help search for useful settings instead of choosing them manually.

A typical tuning workflow is:

1. **Define a tunable model.** Create a model-building function that accepts Keras Tuner's `hp` object. Use it to specify ranges or choices for parameters such as dense-layer units, dropout rate, and learning rate.
2. **Choose a search strategy.** Keras Tuner provides several options:
   - **Random Search** samples configurations from the defined search space.
   - **Hyperband** allocates more training to promising configurations and stops weaker ones early.
   - **Bayesian Optimization** uses previous trial results to guide later choices.
3. **Run the search.** Set an objective such as validation accuracy or validation loss, then call `tuner.search(...)` with the training data.
4. **Select and evaluate a configuration.** Retrieve the best hyperparameters with `tuner.get_best_hyperparameters(...)`, then train and evaluate a final model using the selected settings.

For example, a search might compare different layer sizes, dropout rates, and learning rates. Select settings using validation data, and keep a separate test set for final evaluation.