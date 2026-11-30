from sklearn.model_selection import cross_validate

from metrics import SCORING, summarize_results


def cross_validation(model, X_train, y_train, cv):
    results = cross_validate(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring=SCORING,
        error_score="raise"
    )

    return summarize_results(results)


def train_model(model, X_train, y_train):
    model.fit(X_train, y_train)

    return model