# CMT Data Science Interview Project – Machine Learning

Welcome to CMT! We're excited to have you here and look forward to working with you on this engaging project.

This project will test your:

* Understanding of Machine Learning
* Programming proficiency
* Feature extraction expertise
* Handling of non-standard data
* Ability to leverage existing open-source foundation models to extract embeddings for downstream tasks
* Problem-solving skills for ambiguous and complex challenges
* Working effectively under time constraints

All of these technical skills are essential for day-to-day work at CMT.

Most importantly, this is an opportunity for us to get to know you and for you to understand how we work at CMT.

## Timeline

* **2 days before**: Read through the project description and discuss any questions with Bill Bradley or other team members.
* **1 day before**: Explore the data, create visualizations, and experiment with approaches. By this time, you should have loaded the data and developed a concrete plan for tackling the problem. Please reach out with any questions.
* **Day of**: Submit your test set predictions and prepare your presentation. You'll present to the team and participate in several one-on-one interviews. 

## Project Description

The training data (`train.txt`) is a time series dataset structured in a non-standard format.

The dataset contains 370 utterances of a vowel by 9 male speakers, corresponding to labels 0-8. Note that every speaker speaks the exact same vowel. The data is divided into blocks separated by `\n\n`. Each block contains a variable number of rows (representing time points) and exactly 12 columns. To simplify the project given the one-day timeframe, we have transformed the original audio signal into 12 [LPC Cepstrum coefficients](cepstral_analysis.pdf), which is a standard practice in speech recognition for achieving high performance.

In summary, the training data contains 370 blocks. At each time point (row), there is a 12-dimensional vector (columns) corresponding to the LPC Cepstrum coefficients we calculated. Each block represents one of nine different speakers speaking the same vowel.

The blocks can vary from 7-29 time points, corresponding to 0.7s - 2.9 seconds of audio.

Additionally, you will find `test.txt`, which is the test dataset in the same format as `train.txt`.

You will also find `train_block_labels.txt`, which indicates which label corresponds to which block.

For example, the first number in `train_block_labels.txt` is 31, meaning that the first 31 blocks correspond to label 0. The second number is 35, meaning that the next 35 blocks correspond to label 1.

## Modeling Approaches

We expect you to build models using the following **approaches**:

1. **Foundation Model Embeddings**: Leverage embeddings from existing open-source foundation models. For example, you could use [MOIRAI](https://huggingface.co/Salesforce/moirai-1.1-R-small), a time series foundation model, to extract embeddings and use them for downstream classification tasks.

2. **Conventional Machine Learning (optional)**: If you have additional time or want to establish a baseline, you can explore traditional machine learning approaches such as classical algorithms (SVM, Random Forest, etc.) with feature engineering, or standard neural networks.

**Important Note**: We care more about your thinking process, methodology, and approach than the final model performance. Focus on clearly explaining your reasoning, experimentation process, and insights gained from both approaches.

## Deliverables

### Test Set Predictions
Email your test set predictions and code to Sandeep and Burak (sbadrinath@cmtelematics.com and berem@cmtelematics.com). We will evaluate your performance on the test set and discuss your thought process and methodology for solving the problem.

Please submit your predictions on the test set in the following format:

```
block_num,prediction
0,3
1,2
2,3
3,5
4,0
...
268,8
269,1
```

That is make sure you have the headers:

1. `block_num`, which corresponds to the block on the test set,
2. `prediction`, which is a number `0-8`.

See `sample_submission.csv` for an example of the submission file.

### Training and Feature Extraction Code in Python

In addition to your predictions, please submit the Python code for **both modeling approaches**:
- Conventional machine learning implementation
- Foundation model embeddings implementation

Include sufficient comments to understand your approach, methodology, and reasoning for each method.

### Grading

While we will evaluate technical performance (based on the worst-performing speaker), **we prioritize your thinking process, methodology, and approach over final model performance**. 

Key evaluation criteria include:
- Quality of your reasoning and problem-solving approach
- Insights gained from experimentation
- Code quality and documentation
- Presentation of results and findings

Ensure that your models perform reasonably well across all speakers in your training set, but focus primarily on demonstrating clear, logical thinking and thorough experimentation.

## Advice

Time will pass quickly, so we recommend:

* **Establish a feedback loop early**: Start with simple, naive features and a scoring metric so you can evaluate which changes improve performance. Innovation is proportional to the number of iterations you can complete.
* **Visualize the data**: Plot the data to gain intuition about patterns and structure.
* **Document your thinking**: Keep notes on your reasoning, experiments, and insights as you work through both approaches.
* **Avoid overfitting**: Ensure your model generalizes well to unseen data.
* **Stay focused**: We understand that one day is limited time. Focus on thinking through the problem in a principled, logical way rather than achieving perfection.
