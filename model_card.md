Model Card
For additional information, see the Model Card paper: https://arxiv.org/pdf/1810.03993.pdf

## Model Details

This model was developed as part of the WGU D501 machine learning deployment project, Deploying a Scalable ML Pipeline with FastAPI.
The model uses a supervised machine learning classification algorithm to predict whether an individual's annual income exceeds $50,000 based on demographic, educational, and employment-related characteristics contained in the census dataset.
The model was implemented using Python and the scikit-learn RandomForestClassifier.
### Model configuration:
	Algorithm: Random Forest Classifier
	Number of estimators: 100
	Random state: 42
	Training data allocation: 80%
	Evaluation data allocation: 20%
	Machine learning library: scikit-learn
	Categorical preprocessing: OneHotEncoder
	Target variable preprocessing: LabelBinarizer
	Model serialization: Pickle
	API framework: FastAPI

The trained model, categorical encoder, and label binarizer are saved as separate serialized files for reuse during inference.

The model produces one of two income classifications:
	<=50K: Annual income less than or equal to $50,000
	50K: Annual income greater than $50,000

## Intended Use

The intended use of this model is to demonstrate the development, evaluation, testing, and deployment of a machine learning classification pipeline through a REST API.

The model is designed for educational and analytical purposes, including:
	• Demonstrating supervised machine learning classification.
	• Evaluating model performance across categorical data slices.
	• Demonstrating model serialization and reuse.
	• Providing predictions through FastAPI endpoints.
	• Implementing automated testing and continuous integration using GitHub Actions.

The model is not intended to determine eligibility for employment, lending, insurance, housing, government assistance, or other high-impact financial or socioeconomic decisions.

## Training Data

The model was trained using the census dataset provided in the project repository at data/census.csv.

The dataset contains demographic, educational, employment, and financial characteristics associated with individuals and their corresponding income classifications.

The dataset was divided into training and evaluation datasets using an 80/20 train-test split with a random state of 42 to support reproducibility.

The following categorical features were processed using one-hot encoding:
	Workclass
	Education
	Marital status
	Occupation
	Relationship
	Race
	Sex
	Native country

Numerical features were retained without additional scaling because the Random Forest algorithm does not generally require feature normalization.

The categorical encoder was fitted using the training dataset and configured to ignore previously unseen categories during inference. 

The target variable, salary, was converted into binary labels using LabelBinarizer.

Missing categorical values represented by question marks were retained as categorical values during preprocessing.

## Evaluation Data

The evaluation dataset consisted of the remaining 20% of the census dataset that was not used during model training.

The evaluation dataset contained 6,513 observations.

The evaluation data was processed using the categorical encoder and label binarizer fitted on the training dataset to maintain consistent preprocessing and prevent information leakage from fitting preprocessing transformations on the evaluation data.

Model performance was evaluated using the complete evaluation dataset and individual categorical slices.

Categorical slice evaluation was performed across all eight categorical features to identify differences in predictive performance among demographic and socioeconomic groups.

The results of the categorical slice analysis are stored in slice_output.txt.

## Metrics

The model was evaluated using precision, recall, and F1 score.

Precision measures the proportion of predicted positive income classifications that were correct.

Recall measures the proportion of actual positive income classifications that were correctly identified by the model.

F1 score represents the harmonic mean of precision and recall, providing a combined measure of classification performance.

Overall Model Performance

| Metric | Score | Percentage |
|---|---:|---:|
| Precision | 0.7391 | 73.91% |
| Recall | 0.6384 | 63.84% |
| F1 Score | 0.6851 | 68.51% |

The model demonstrates higher precision than recall, indicating that it is more successful at producing correct positive predictions than identifying all individuals whose income exceeds $50,000.

Categorical Slice Performance
Selected categorical slice results are presented below.

| Feature | Category | Count | Precision | Recall | F1 Score |
|---|---|---:|---:|---:|---:|
| Sex | Female | 2,126 | 0.7256 | 0.5107 | 0.5995 |
| Sex | Male | 4,387 | 0.7410 | 0.6607 | 0.6985 |
| Race | Amer-Indian-Eskimo | 71 | 0.6000 | 0.6000 | 0.6000 |
| Race | Asian-Pac-Islander | 193 | 0.7857 | 0.7097 | 0.7458 |
| Race | Black | 599 | 0.7407 | 0.6154 | 0.6723 |
| Race | Other | 55 | 1.0000 | 0.6667 | 0.8000 |
| Race | White | 5,595 | 0.7372 | 0.6366 | 0.6832 |
| Education | Bachelors | 1,053 | 0.7569 | 0.7333 | 0.7449 |
| Education | HS-grad | 2,085 | 0.6460 | 0.4232 | 0.5114 |
| Education | Masters | 369 | 0.8263 | 0.8502 | 0.8381 |
| Education | Doctorate | 77 | 0.8500 | 0.8947 | 0.8718 |
| Workclass | Private | 4,578 | 0.7362 | 0.6384 | 0.6838 |
| Workclass | Federal-gov | 191 | 0.7971 | 0.7857 | 0.7914 |
| Workclass | Unknown (?) | 389 | 0.6800 | 0.4048 | 0.5075 |
| Occupation | Other-service | 667 | 0.7143 | 0.1923 | 0.3030 |
| Occupation | Prof-specialty | 828 | 0.7798 | 0.7679 | 0.7738 |

The categorical slice analysis demonstrates that model performance varies across demographic, educational, and occupational groups.
For example, the male category achieved an F1 score of 0.6985, compared with 0.5995 for the female category, representing a difference of 9.90 percentage points. Recall also differed between these categories by 15.00 percentage points.

Educational attainment demonstrated substantial performance differences. Individuals in the Doctorate category achieved an F1 score of 0.8718, compared with 0.5114 for the HS-grad category.

Complete categorical slice results are available in slice_output.txt.

## Ethical Considerations

The census dataset includes sensitive demographic characteristics, including race, sex, marital status, and native country. The inclusion of these characteristics introduces the potential for algorithmic bias and unequal predictive performance across population groups.

Historical income data may reflect existing socioeconomic inequalities, discriminatory employment practices, differences in educational opportunities, and other systemic disparities. Consequently, a model trained on historical data may reproduce or reinforce these patterns.

The categorical slice analysis identified differences in model performance between demographic groups. For example, the model achieved lower recall and F1 scores for female observations than male observations.

The evaluation dataset also contains substantial differences in demographic representation. The White racial category contains 5,595 observations, representing approximately 85.9% of the evaluation dataset. Other racial categories contain considerably fewer observations.

These differences in representation may contribute to less reliable performance estimates for underrepresented groups.
Additionally, several categorical slices achieved perfect reported performance scores despite containing very small sample sizes. These results should not be interpreted as evidence that the model performs reliably for those populations.

The reported performance disparities warrant further investigation but do not independently establish the presence or cause of unlawful discrimination.

The model should not be used as the sole basis for decisions that could negatively affect an individual's employment, financial opportunities, or access to essential services.

## Caveats and Recommendations

The model has several limitations that should be considered before deployment beyond its intended educational purpose.
	The census dataset may not accurately represent current economic conditions, income distributions, or demographic characteristics.
	The fixed $50,000 income threshold may not reflect current purchasing power or contemporary income classifications.
	The evaluation dataset contains unequal representation across demographic and socioeconomic groups.
	Small categorical slices may produce unreliable or misleading performance metrics.
	The categorical slice output reports total observations but does not separately report positive and negative class support.
	Perfect precision or recall values may be affected by how undefined metrics are handled.
	Missing categorical values may reduce predictive performance.
	Previously unseen categorical values are ignored by the fitted encoder, which may limit predictive reliability for unfamiliar populations.
	The model was evaluated using a single train-test split rather than multiple cross-validation folds.
	The model has not been independently validated against contemporary external datasets.
	Individual categorical slice evaluation does not establish fairness across intersecting demographic groups.

## Future improvements should include:
	Evaluating the model using cross-validation.
	Obtaining more recent and representative training data.
	Investigating class imbalance and demographic representation.
	Reporting positive and negative class support for categorical slices.
	Establishing minimum sample size requirements for subgroup evaluation.
	Evaluating additional fairness metrics across sensitive demographic characteristics.
	Investigating the impact of removing sensitive demographic features and potential proxy variables.
	Monitoring model performance and data drift after deployment.
	Conducting additional validation before considering any real-world application.

The model is suitable for demonstrating machine learning development, evaluation, automated testing, and API deployment within the scope of this educational project. Additional evaluation, fairness assessment, and independent validation would be necessary before considering production use in consequential decision-making environments.