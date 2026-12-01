from models.neural_networks.neural_network import NeuralNetwork


class ModelBuilder:
    """Assembles a model step by step. Each add_* method returns self so calls can be chained."""

    def __init__(self):
        self._layers: list[NeuralNetwork] = []

    def add_layer(self, layer: NeuralNetwork) -> "ModelBuilder":
        self._layers.append(layer)
        return self

    def add_activation(self, activation: NeuralNetwork) -> "ModelBuilder":
        self._layers.append(activation)
        return self

    def build(self) -> NeuralNetwork:
        """Return the assembled model. Needs a container class (for example Sequential), which doesn't exist yet."""
        raise NotImplementedError
