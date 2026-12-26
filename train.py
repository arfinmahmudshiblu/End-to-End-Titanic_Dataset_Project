"""Train and compare candidate models, saving the best by CV accuracy."""
from sklearn.model_selection import StratifiedKFold, cross_val_score

from dataset import load_config, split_data
from model import get_candidates, save_model


def main():
    config = load_config()
    X_train, X_test, y_train, y_test = split_data(config)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=config["random_state"])
    results = {}
    for name, model in get_candidates(config["random_state"]).items():
        scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="accuracy")
        results[name] = scores.mean()
        print(f"{name}: CV accuracy = {scores.mean():.4f} (+/- {scores.std():.4f})")
    best_name = max(results, key=results.get)
    print(f"Best model: {best_name}")
    best_model = get_candidates(config["random_state"])[best_name]
    best_model.fit(X_train, y_train)
    print(f"Test accuracy: {best_model.score(X_test, y_test):.4f}")
    save_model(best_model, config["model_path"])
    print(f"Saved to {config['model_path']}")


if __name__ == "__main__":
    main()
