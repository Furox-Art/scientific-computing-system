"""Tests for ML and Visualization modules."""

from cds.data_analysis import plot_bar, plot_line
from cds.ml import MLP, Layer


def test_layer_forward() -> None:
    layer = Layer(input_size=3, output_size=2, activation="relu")
    out = layer.forward([1.0, 2.0, 3.0])
    assert len(out) == 2
    assert all(val >= 0 for val in out)


def test_mlp_predict() -> None:
    net = MLP([Layer(2, 4, activation="relu"), Layer(4, 1, activation="sigmoid")])
    out = net.predict([0.5, 0.5])
    assert len(out) == 1
    assert 0 <= out[0] <= 1


def test_mlp_train_simple() -> None:
    # Test if loss decreases after training
    X = [[1.0, 0.0], [0.0, 1.0]]
    y = [[1.0], [0.0]]

    net = MLP([Layer(2, 1, activation="sigmoid")])

    def get_loss() -> float:
        total: float = 0.0
        for xi, yi in zip(X, y):
            total += (net.predict(xi)[0] - yi[0]) ** 2
        return total / len(X)

    initial_loss = get_loss()
    net.train(X, y, epochs=10, lr=0.5)
    final_loss = get_loss()

    # Training must actually learn: a no-op train() leaves the loss
    # unchanged and fails both bounds below.
    assert final_loss < initial_loss - 0.1
    assert final_loss < 0.01
    assert net.predict([1.0, 0.0])[0] > 0.9
    assert net.predict([0.0, 1.0])[0] < 0.1


def test_viz_bar_basic() -> None:
    data = {"A": 10.0, "B": 20.0}
    plot = plot_bar(data)
    assert "A" in plot
    assert "B" in plot
    assert "█" in plot


def test_viz_line_basic() -> None:
    y = [1.0, 2.0, 3.0, 2.0, 1.0]
    plot = plot_line(y)
    assert "•" in plot
    assert "max: 3.00" in plot


def test_viz_empty() -> None:
    assert "No data" in plot_bar({})
    assert "No data" in plot_line([])
