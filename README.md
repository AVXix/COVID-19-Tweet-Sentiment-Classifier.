# COVID-19-Tweet-Sentiment-Classifier.
This project is an NLP and Deep Learning research project that focuses on Multi-Class Sentiment Classification. The goal is to analyze COVID-19 related tweets and automatically classify public sentiment into five categories (Extremely Negative, Negative, Neutral, Positive, Extremely Positive).

Here is an explanation of the project workflow and how you can use Keras Tuner to optimize your hyperparameters directly in this environment.

How We Use Keras Tuner for Hyperparameter Optimization
Deep learning models are highly sensitive to hyperparameters (such as the number of nodes in a layer, dropout rates, and learning rates). Instead of guessing these values manually, we use Keras Tuner (a library designed for hyperparameter optimization in TensorFlow) to find the best configuration automatically.

Here is how the process works in practice:

1. Define a Parameterized Model-Building Function
Instead of compiling a static model, you write a helper function build_model(hp) where you replace hardcoded values with "hyperparameter choices" provided by the tuner (hp object):

Layer Units: Replace a static size like Dense(256) with a range of search values: hp.Int('units', min_value=128, max_value=512, step=128)
Dropout Rate: Replace Dropout(0.3) with a search interval: hp.Float('dropout_rate', min_value=0.2, max_value=0.5, step=0.1)
Learning Rate: Provide a list of discrete rates for the optimizer: hp.Choice('learning_rate', values=[1e-2, 1e-3, 5e-4])
2. Choose a Tuning Search Strategy
Keras Tuner offers several powerful search algorithms to explore the defined parameter space:

RandomSearch: Randomly picks configurations. It is simple, fast, and often highly effective.
Hyperband: Uses resource allocation and early-stopping to dynamically discard poorly performing models early in training, speeding up the search significantly.
BayesianOptimization: Builds a probabilistic model of the objective function to choose the next hyperparameters, systematically converging on the absolute best settings.
3. Run and Retrieve Results
Once initialized with a metric to optimize (such as maximizing val_accuracy or minimizing val_loss), you run tuner.search(...) just like your model's standard fit step.

After searching through multiple trials, you can extract the best settings using:

best_hps = tuner.get_best_hyperparameters(num_trials=1)[0]
print(best_hps.get('units'))
You then retrain your final model on the entire dataset using these optimal configurations to get the best possible final classification metrics!
