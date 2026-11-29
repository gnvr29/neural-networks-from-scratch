# Neural Networks - Historical Background
This section gives a timeline of how the field of AI, all the steps of how neural networks got first conceptualized and implemented, up until the creation of Chat GPT.

As someone with no Neural Networks background, it is great to start here and understand the premises, and fundamentals behind all the maths and complex archtiectures used nowadays, and, most importantly, why things are the way they are.

**OBS:** any sections marked with "*" are optional. Mostly due to it being more of an interesting topic, research or idea proposed, related to the attempt of replicating the human brain on a computer, rather than something actually useful to our understanding of modern neural networks.

## *The beginning*
Neural networks were first conceptualized in 1943 at the University of Chicago, by Warren McCulloch and Walter Pitts, who introduced the first mathematical model of a neural network, which aimed to mimic the functioning of the human brain. 

They provided a way to describe brain functions in abstract terms, and showed that simple elements connected in a neural network can have immense computational power.

The paper received little attention until its ideas were applied by John von NeumannOffsite Link, Norbert WienerOffsite Link, and others.

## *Biological inspiration*
In 1949, Donald O'Hebb introduced presented a leraning hypothesis which was later named *Hebbian Learning*. It described how biological neurons modify their connections as a result of experience. 

Hebb basically stated that the strength of the connections between connected neurons should increase if they are active at the same time, since it suggests they are processing correlated signals and related features.

It originated the famous phrase: *"Neurons that fire together, wire together"*.

- **Fire together:** when two connected (biological) neurons are activated simultaneously or in rapid succession.
- **Wire together:** the strength of the physical connection between them (synapse) increases.

Conversely, an extension to this principle is often summarized as: *"Neurons that fire out of sync, lose their link"*. That means that, if a neuron is active when the other isn't, their connection weakens overtime.

## *Dartmouth Conference*
The Dartmouth Summer Research Project on Artificial Intelligence was a 1956 6-week summer workshop widely considered to be the founding event of artificial intelligence as a field.

The workshop was proposed and organized by a visionary group of young researchers: John McCarthy (who famously coined the term "artificial intelligence" for the event), Marvin Minsky, Nathaniel Rochester, and Claude Shannon.

The proposal for the conference as boldly stated as: *"Every aspect of learning or any other feature of intelligence can in principle be so precisely described that a machine can be made to simulate it."*

Instead of presenting papers, a group of mathematicians, computer scientists, and psychologists gathered to discuss to make machines use language, form abstractions, solve complex problems, and simulate human thinking.

It was where the term ARTIFICIAL INTELLIGENCE was coined, and laid the foundations by defining early goals like natural language processing (NLP), automated reasoning, and **neural network simulation**.

## *The perceptron*
In 1958, psychologist Frank Rosenblatt developed the perceptron: an early, single-layer neural network inspired by biological neurons.

Just as biological neurons receive inputs, integrate them, and fire an electrical signal if a threshold is crossed, the perceptron takes numerical inputs, multiply them by weights, adds a bias, and passes the result through a threshold activation function to make a binary decision.

![The perceptron](../images/perceptron.png)

* ***Neurons:*** in perceptrons, neurons are mathematical and computational decision making nodes. They are mathematical functions which perform two main operations:
    * **Agregate Information:** takes multiple numerical inputs (ex: pixel values from an image), multiply each by the corresponding weight, and adds them together;
    * **Fires an Output:** passes that aggregated sum through a rule to decide whether to output a 0 (inactive) or 1 (active)

* ***Weights:*** represent the importance, strength, or influence of each input connection to the neuron.
    * If an input has a large positive weight, it highly encourages that neuron to be activated (fire) when that specific input is present;
    * If an input has negative weight, it acts as an inhibitor, actively discouraging the neuron from firing;
    * If a weight is close to zero, that particular input has little to no effect on the neuron's decision;
    * During the training process of the perceptron, the algorithm iteratively adjusts these weights based on mistakes until it finds the ideal combination of weights to correctly classify the inputs.

* ***Bias:*** determines how hard it is for a neuron to "fire". 
    * A high positive bias makes it easier for a neuron to activate, even with weak inputs; 
    * A negative bias requires stronger inputs to activate the neuron; 
    * Mathematically speaking, the bias allows the network to shift the activation function to the left or right;
    * Without moving it, the activation function of a neuron would always be anchored to zero, regardless of how important that specific neuron might be, since a weighted sum of 0 would always cause an activation.

* ***Activation Function:*** is the mathematical function which decides whether the neuron should "fire" or not based on the inputs weigthed sum. In the original perceptron, this was a simple threshold function, also called a step function:
    * If the total weighted sum + bias is greather than or equal to a certain threshold, the function outputs a 1 (neuron fires);
    * If the total weighted sum + bias is smaller than the threshold, the function outputs a 0 (neuron does no fire).

* ***Output:*** 
    * In classification tasks, it usually represents a probability between 0 and 1 (binary classification) or a vector with a probability distribution (multi-class classification);
    * In regression tasks it may represent a continuous numerical value, and in generative/sequence tasks it may represent the next symbol;
    * Represented by a letter with a hat accent ^ (the reason is that, in ML and statistics, it is used to represent an estimate, or approximate value, as opposed to the true underlying ground-truth value without the hat).

The first physical implementation of the algorithm was the Mark I Perceptron. Built as a custom hardware rather than software running on a modern computer, it famously succeeded in recognizing simple visual patterns like basic numbers.

The perceptron is legendary in AI because it was the first algorithmic model that could learn from data, rather than just executing hard-coded rules, and it introduced the foundational architecture of artificial neurons: take inputs, multiply by weights, add a bias and apply the activation function. Almost every deep learning model today is built upon this foundation.

## *Adaline*
Following the perceptron, ADLAINE was developed by Bernard Widrow and Tedd Hoff at Stanford University, and stands for Adaptive Linear Neuron (later renamed Adaptive Linear Element). Like the perceptron, it was a single layer network.

Unlike the perceptron, it introduced a linear combination of inputs that calculated a continuous output before making a final decision. More importantly, it introduced a new learning rule (often associated with the Widrow-Hoff learning rule or Least Mean Squares) that adjusted its weights based on minimizing the continuous error, rather than just reacting to classification mistakes. The ADALINE machine was built using custom electronic components, including electrochemical cells called "memistors," to physically house and demonstrate the adaptive neural network circuit.

## *AI Winter*
This excerpt points to a critical turning point in AI history: the publication of the 1969 book Perceptrons by mathematicians Marvin Minsky and Seymour Papert.

Minsky and Papert rigorously analyzed the single-layer perceptron using geometry and linear algebra. They mathematically proved that a single-layer network is strictly limited to drawing a linear boundary (a straight line or flat hyperplane) to separate classes of data.

The most famous example they used to prove this was the XOR (Exclusive OR) logical operator:

* An XOR gate returns true (1) if either of its two inputs is true, but returns false (0) if both are true or both are false.

* When you plot the inputs and outputs of an XOR gate on a 2D graph, the points representing 1s and 0s are diagonally opposite each other.

* Try as you might, you cannot draw a single straight line that cleanly separates the 1s from the 0s. Because a single-layer perceptron can only draw linear boundaries, it completely fails to solve XOR.

Because Minsky and Papert were highly influential in the computer science community, their mathematical proof convinced most researchers that neural networks were a dead end—incidental toys that couldn't handle complex, non-linear real-world logic.

This led to a severe backlash: funding dried up, academic institutions cut research programs, and the field entered a multi-decade stagnation period known as the First AI Winter. Neural network research didn't truly recover until the 1980s, when researchers popularized multi-layer networks and the backpropagation algorithm (allowing networks to stack layers and learn non-linear boundaries by curving them through hidden layers).

## *Backpropagation*
Published in 1974 by Paul Werbos.

This is what pulled AI research back from stagnation, after the AI Winter. Minsky and Papert proved that single layer perceptrons couldn't solve non-linear problems, and, to move past single layers, networks had to have hidden layers.

Stacking hidden layers, however, created a new problem: **how do you train them?**

Backpropagation is short for *backward propagation of errors*, and is the **foundational mathematical algorithm used to train multi-layer neural networks**. 

Before backpropagation, researchers didn't have a way to figure out how much individual weights deep inside a multi-layer network contributedd to a final mistake. If a network with multiple hidden layers made an error, changing the weights randomly or adjusting only the final output layer wasn't enough to solve complex, non-linear problems.

![Backpropagation](../images/backpropagation.png)

In his PhD dissertation at Harvard, Paul Werbos was the first to describe the application of the mathematical chain rule of calculus to **systematically calculate gradients backward through a multi-layer network**. This allowed the network to **evaluate errors at the output and propagate the error gradients through the network's layers backwards, from the output layer to the inputs layer**. 

*ATTENTION:* Paul Werbos's paper was primarily focused on applied maths, statistics and dynamic systems. He showed that applying the calculus chain rule backward through multiple layers of a computational graph allows you to calculate exact derivatives, the error gradients, efficiently. After the beginning of the AI winter, Werbos framed his dissertation around general social science forecasting and regression rather than building practical AI systems. He discovered and formulated the mathematical algorithm for multi-stage systems. The first application of this algorithm in AI was the Multi-layer perceptron.

## *Recurrent Neural Networks (RNNs) and the Path to Memory*
While backpropagation and multi-layer perceptrons solved the issue of processing static, non-linear data, researchers still needed a way to process sequential data, such as text, speech, or time series. To do this, they introduced loops into the network architectures, allowing information to persist.

### *The Hopfield Network (1982)* *
Before modern RNNs processed time series, physicist John Hopfield developed the **Hopfield Network** in 1982. This was an early form of a recurrent neural network designed to act as an associative memory system. 
Unlike a standard feedforward network where data moves strictly in one direction, a Hopfield Network's connections are bidirectional, and every neuron is connected to almost every other neuron. Using binary neurons (firing or not-firing), the network updates iteratively until it settles into a stable state, effectively "recalling" a complete memory from a partial or corrupted input.

### *The Boltzmann Machine (1985)* *
Building upon the associative memory concepts of the Hopfield Network, Geoffrey Hinton and Terrence J. Sejnowski developed the **Boltzmann Machine** in 1985. Named after Austrian scientist Ludwig Boltzmann, it is also a type of recurrent neural network using binary neurons with bidirectional connections. However, it introduced stochastic (random) mechanics and hidden units, allowing the network to learn underlying probability distributions of complex datasets.

### *The Multilayer Perceptron & The Formal RNN (1986)*
The year 1986 was a massive turning point. 
First, **David Rumelhart, Geoffrey Hinton, and Ronald Williams** formally proposed the **Multilayer Perceptron (MLP)**. By popularizing backpropagation and using non-linear but differentiable activation functions (instead of the perceptron's binary step function), they proved that neural networks could successfully learn non-linear boundaries.

In that same year, the modern concept of the **Recurrent Neural Network (RNN)** was formalized by David Rumelhart. 
- **The Goal:** To improve the memory of a network when working with sequential data. 
- **The Mechanism:** Instead of just passing inputs forward, an RNN uses the output of its hidden neurons from the previous time step as an additional input for the current time step. Because it generates a hidden state as a function of the previous hidden state and the current input, it inherently possesses a form of short-term memory.

### *LSTMs (Long Short-Term Memory) (1997)*
While standard RNNs were a breakthrough, they had a critical flaw: the **vanishing gradient problem**. When processing long sequences, the gradients used to update the weights would exponentially shrink, making it nearly impossible for the network to remember information from earlier in the sequence.

To solve this, Sepp Hochreiter and Jürgen Schmidhuber introduced the **Long Short-Term Memory (LSTM)** network in 1997. 
LSTMs built directly upon the RNN architecture but introduced a complex "gating" mechanism. These gates explicitly controlled what information the network should keep, forget, or output at each step, partially solving the vanishing gradient problem and cementing LSTMs as the standard for sequence modeling for decades.

## *CNNs - Convolutional Neural Networks*
