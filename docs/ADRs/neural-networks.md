# ADR - Neural Networks Implementation
This document documents the decisions regarding the implementation of each neural network class.

## Decision 1: Representation of the networks

**Status:** Accepted

**Context:** The goal is to implement an MLP, an RNN and a transformer from scratch. A neural network is mathematically a directed acyclic graph, and the chosen approach is a stack of layers with a manual backward pass.

**Approach:** Layer stack (module-based). Each layer implements `forward(x)` and `backward(grad_out)`. A model is a container that calls layers in order, then in reverse order. Simple and explicit, but it handles only linear chains without extra work (skip connections and branching are awkward).

**Decision:**
- MLP: layer stack.
- RNN: layer stack with manual backpropagation through time. Cache per-step activations during the forward pass, then loop backward over the steps and sum the weight gradients.
- Transformer: hand-written backward pass for each block (attention, layer norm, feed-forward, residual). Residual connections and attention create several data paths, so gradients from each path must be summed. Gradient checks guard against errors.

**Consequences:**
- The MLP and RNN teach backpropagation directly, with each layer's math visible.
- Correctness is verified with numerical gradient checks, `(f(w+ε) - f(w-ε)) / 2ε`, compared against the analytic gradient.

## Decision 2: Shared base class `NeuralNetwork`

**Status:** Accepted (implemented in `code/models/neural_networks/neural_network.py`)

**Context:** The MLP, RNN and transformer, and their components, all need the same interface so a container model can compose them without knowing their types.

**Decision:** An abstract base class (`abc.ABC`) represents anything with a forward and a backward pass: a layer, an activation or a full model.

| Member | Purpose |
|---|---|
| `__init__()` | Sets `training = True`. Subclasses call `super().__init__()`. |
| `forward(x)` | Abstract. Computes the output and caches what `backward` needs. |
| `backward(grad_out)` | Abstract. Receives dLoss/dOutput, stores parameter gradients, returns dLoss/dInput. |
| `parameters()` | Learnable tensors. Defaults to `[]`, so activations need no override. |
| `gradients()` | Gradients in the same order as `parameters()`. Defaults to `[]`. |
| `zero_grad()` | Zeroes gradients in place with `grad[...] = 0`. |
| `train()` / `eval()` | Toggle the `training` flag, needed later for dropout and batch norm. |
| `__call__(x)` | Delegates to `forward`. |

**Deliberately excluded from the base class:**
- Size attributes (`input_size`, `hidden_size`, `output_size`). They differ by architecture (an RNN has a hidden state size, a transformer has `d_model` and `n_heads`).
- The forward-pass cache. Each subclass decides what to store.
- Learning rate and optimizer. These live in `algorithms/stochastic_gradient_descent.py`.
- The loss function. It takes `(prediction, target)` and has no `grad_out` input, so it gets its own base class.

**Consequences:**
- A container model overrides `parameters()` and `gradients()` by concatenating its children's lists, in the same order for both.
- `zero_grad()` assumes gradients support in-place item assignment (for example NumPy arrays). If plain Python lists are used, it must be changed or overridden.
- Because a container is itself a `NeuralNetwork`, models can be nested (for example transformer blocks inside a transformer).

## Decision 3: Tooling

**Status:** Accepted

**Decision:** Use `uv` for environment and dependency management (`pyproject.toml` and `uv.lock` committed, `.venv` ignored). Tests run with `pytest`, with `pythonpath = ["code"]` configured so modules under `code/` are importable.

## Decision 4: Selecting architecture and options (builder and trainer)

**Status:** Accepted (design only, not implemented)

**Context:** The user should be able to select any option described in `docs/sections` (activation functions, softmax, batch normalization, dropout, weight initialization, loss functions, label smoothing, gradient descent, Adam, weight decay, metrics). These are different kinds of things. Some are layers inside the model, some are per-layer settings, and some belong to training or evaluation, so a model builder alone cannot cover them.

**Options considered:**
1. The architecture is implied by the layers added to a generic builder.
2. The builder takes the architecture as its first choice, and exposes only the options that make sense for it.
3. The concrete model classes (`MultiLayerPerceptron`, `RNN`, `Transformer`) are the architecture choice, and users construct them directly.

**Decision:** A combination of 2 and 3.
- `MultiLayerPerceptron`, `RNN` and `Transformer` are concrete `NeuralNetwork` subclasses. Each validates its own constructor parameters (sizes, `d_model`, `n_heads`, and so on).
- `ModelBuilder` selects the architecture in its first call (`ModelBuilder.mlp()`, `.rnn()`, `.transformer()`), then applies the options of that architecture and returns the model with `build()`.
- Components are selected by name through one registry per category, so `"relu"`, `"he"`, `"adam"` or `"cross_entropy"` resolve to classes.
- Training and evaluation are configured separately. `Trainer` takes the built model, a loss, an optimizer (weight decay is an optimizer option, label smoothing is a loss option) and metrics.
- Backpropagation is not selectable. Every `NeuralNetwork.backward` implements it.

**Mapping of `docs/sections` to the design:**

| Section | Where it lives |
|---|---|
| Activation functions, softmax, batch normalization, dropout | `NeuralNetwork` subclasses, selected through `ACTIVATIONS` and added by the builder |
| Weight initialization | `Initializer` classes, selected through `INITIALIZERS`, passed to layers with weights |
| Loss functions, label smoothing | `Loss` classes, selected through `LOSSES`, label smoothing is a loss option |
| Gradient descent, Adam, weight decay | `Optimizer` classes, selected through `OPTIMIZERS`, weight decay is an optimizer option |
| ML metrics, statistics | `Metric` classes, selected through `METRICS` |
| Backpropagation | `backward` of each `NeuralNetwork` |

**Class diagram:**

```mermaid
classDiagram
    class NeuralNetwork {
        <<abstract>>
        +bool training
        +forward(x)*
        +backward(grad_out)*
        +parameters() list
        +gradients() list
        +zero_grad()
        +train()
        +eval()
    }

    class MultiLayerPerceptron
    class RNN
    class Transformer
    class Linear
    class Activation {
        <<abstract>>
    }
    class ReLU
    class Sigmoid
    class GELU
    class Softmax
    class Dropout
    class BatchNorm
    class Sequential {
        +layers list
    }

    NeuralNetwork <|-- MultiLayerPerceptron
    NeuralNetwork <|-- RNN
    NeuralNetwork <|-- Transformer
    NeuralNetwork <|-- Linear
    NeuralNetwork <|-- Activation
    NeuralNetwork <|-- Softmax
    NeuralNetwork <|-- Dropout
    NeuralNetwork <|-- BatchNorm
    NeuralNetwork <|-- Sequential
    Activation <|-- ReLU
    Activation <|-- Sigmoid
    Activation <|-- GELU
    Sequential o-- NeuralNetwork : contains
    MultiLayerPerceptron *-- Sequential : uses

    class ModelBuilder {
        +mlp()$ ModelBuilder
        +rnn()$ ModelBuilder
        +transformer()$ ModelBuilder
        +add_layer(layer) ModelBuilder
        +add_activation(name) ModelBuilder
        +build() NeuralNetwork
    }
    ModelBuilder ..> NeuralNetwork : builds
    ModelBuilder ..> MultiLayerPerceptron : creates
    ModelBuilder ..> RNN : creates
    ModelBuilder ..> Transformer : creates

    class Initializer {
        <<abstract>>
        +initialize(shape)*
    }
    class Loss {
        <<abstract>>
        +forward(prediction, target)*
        +backward()*
    }
    class Optimizer {
        <<abstract>>
        +step(parameters, gradients)*
    }
    class Metric {
        <<abstract>>
        +update(prediction, target)*
        +compute()*
    }
    class Registry {
        ACTIVATIONS
        INITIALIZERS
        LOSSES
        OPTIMIZERS
        METRICS
    }
    class Trainer {
        +fit(data)
        +evaluate(data)
    }

    Linear ..> Initializer : uses
    ModelBuilder ..> Registry : resolves names
    Trainer o-- NeuralNetwork : model
    Trainer o-- Loss
    Trainer o-- Optimizer
    Trainer o-- Metric
    Trainer ..> Registry : resolves names
```

**Consequences:**
- The architecture is a single, visible choice at the top of the user's code, and each architecture validates its own options.
- The builder gains one set of methods per architecture. If that grows too large, split it into one builder per architecture sharing a common base.
- Softmax is usually fused with cross-entropy for numerical stability and a simpler gradient. Decide whether it is a standalone layer, part of the loss, or both.
- The RNN and transformer are built from blocks (an RNN layer, a transformer block) rather than a flat sequence of layers.

## Open items
- `MLP.py` is unfinished. `hidden_layers_size` should become a list of sizes, and the import should be fixed to work with the `code/` path (`from models.neural_networks.neural_network import NeuralNetwork`).
- Decide whether to use NumPy for array math or implement tensors in pure Python.
- Create the `Sequential` container, `Loss`, `Optimizer`, `Initializer` and `Metric` base classes, and the registries.
- Move `ModelBuilder` from `code/activation_functions/` to `code/models/neural_networks/`.
