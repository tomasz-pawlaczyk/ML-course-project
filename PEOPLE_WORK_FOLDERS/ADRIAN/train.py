from sklearn.model_selection import cross_validate

from metrics import SCORING, summarize_results


def evaluate_cv(model, split):
    results = cross_validate(
        model,
        split.X_train,
        split.y_train,
        cv=split.cv,
        scoring=SCORING,
        error_score="raise"
    )

    return summarize_results(results)


def train_model(model, X_train, y_train):
    model.fit(X_train, y_train)

    return model