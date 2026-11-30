# Neural Networks - Historical Background
This section gives a timeline of how the field of AI, all the steps of how neural networks got first conceptualized and implemented, up until the 2017 paper *Attention Is All You Need*, which introduced the Transformer.

As someone with no Neural Networks background, it is great to start here and understand the premises, and fundamentals behind all the maths and complex architectures used nowadays, and, most importantly, why things are the way they are.

**OBS:** any sections marked with "*" are optional. Mostly due to it being more of an interesting topic, research or idea proposed, related to the attempt of replicating the human brain on a computer, rather than something actually useful to our understanding of modern neural networks.

## *The beginning*
Neural networks were first conceptualized in 1943 at the University of Chicago, by Warren McCulloch and Walter Pitts, who introduced the first mathematical model of a neural network, which aimed to mimic the functioning of the human brain. 

They provided a way to describe brain functions in abstract terms, and showed that simple elements connected in a neural network can have immense computational power.

The paper received little attention until its ideas were applied by John von Neumann, Norbert Wiener, and others.

### *Why it matters for what comes next*
McCulloch and Pitts showed that networks of simple on/off units can, in principle, compute logical functions. Their neurons had fixed weights and no way to learn, so the open question was how a network could learn from experience. The next sections start to answer it, first with Hebb's idea and then with the perceptron.

## *Biological inspiration*
In 1949, Donald O. Hebb presented a learning hypothesis which was later named *Hebbian Learning*. It described how biological neurons modify their connections as a result of experience. 

Hebb basically stated that the strength of the connections between connected neurons should increase if they are active at the same time, since it suggests they are processing correlated signals and related features.

It originated the famous phrase: *"Neurons that fire together, wire together"*.

- **Fire together:** when two connected (biological) neurons are activated simultaneously or in rapid succession.
- **Wire together:** the strength of the physical connection between them (synapse) increases.

Conversely, an extension to this principle is often summarized as: *"Neurons that fire out of sync, lose their link"*. That means that, if a neuron is active when the other isn't, their connection weakens over time.

### *Why it matters for what comes next*
Hebb's idea that connections strengthen with use was the first answer to how a network could learn: by adjusting the strength of its connections. Modern training is driven by error instead of correlation, but the principle that learning means adjusting weights is the same, and the perceptron turned it into an algorithm.

## *Dartmouth Conference*
The Dartmouth Summer Research Project on Artificial Intelligence was a 1956 6-week summer workshop widely considered to be the founding event of artificial intelligence as a field.

The workshop was proposed and organized by a visionary group of young researchers: John McCarthy (who famously coined the term "artificial intelligence" for the event), Marvin Minsky, Nathaniel Rochester, and Claude Shannon.

The proposal for the conference boldly stated: *"Every aspect of learning or any other feature of intelligence can in principle be so precisely described that a machine can be made to simulate it."*

Instead of presenting papers, a group of mathematicians, computer scientists, and psychologists gathered to discuss how to make machines use language, form abstractions, solve complex problems, and simulate human thinking.

It was where the term ARTIFICIAL INTELLIGENCE was coined, and laid the foundations by defining early goals like natural language processing (NLP), automated reasoning, and **neural network simulation**.

### *Why it matters for what comes next*
Dartmouth gave the field a name, a community and ambitious goals, with neural networks as one of the approaches on its agenda. The optimism it created attracted the funding and research that produced the perceptron, but it also set expectations that were hard to meet, which contributed to the winters described later.

## *The perceptron*
In 1958, psychologist Frank Rosenblatt developed the perceptron: an early, single-layer neural network inspired by biological neurons.

Just as biological neurons receive inputs, integrate them, and fire an electrical signal if a threshold is crossed, the perceptron takes numerical inputs, multiplies them by weights, adds a bias, and passes the result through a threshold activation function to make a binary decision.

![The perceptron](../images/perceptron.png)

* ***Neurons:*** in perceptrons, neurons are mathematical and computational decision making nodes. They are mathematical functions which perform two main operations:
    * **Aggregate Information:** takes multiple numerical inputs (ex: pixel values from an image), multiply each by the corresponding weight, and adds them together;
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

* ***Activation Function:*** is the mathematical function which decides whether the neuron should "fire" or not based on the inputs weighted sum. In the original perceptron, this was a simple threshold function, also called a step function:
    * If the total weighted sum + bias is greater than or equal to a certain threshold, the function outputs a 1 (neuron fires);
    * If the total weighted sum + bias is smaller than the threshold, the function outputs a 0 (neuron does not fire).

* ***Output:*** 
    * In classification tasks, it usually represents a probability between 0 and 1 (binary classification) or a vector with a probability distribution (multi-class classification);
    * In regression tasks it may represent a continuous numerical value, and in generative/sequence tasks it may represent the next symbol;
    * Represented by a letter with a hat accent ^ (the reason is that, in ML and statistics, it is used to represent an estimate, or approximate value, as opposed to the true underlying ground-truth value without the hat).

The first physical implementation of the algorithm was the Mark I Perceptron. Built as a custom hardware rather than software running on a modern computer, it famously succeeded in recognizing simple visual patterns like basic numbers.

The perceptron is legendary in AI because it was the first algorithmic model that could learn from data, rather than just executing hard-coded rules, and it introduced the foundational architecture of artificial neurons: take inputs, multiply by weights, add a bias and apply the activation function. Almost every deep learning model today is built upon this foundation.

### *Why it matters for what comes next*
The perceptron set the template that every later network reuses: inputs, weights, a bias and an activation function, with the weights learned from data. Its limit is that it can only draw a single linear boundary. ADALINE improves how it learns, and the XOR problem then shows why more layers were needed.

## *ADALINE*
Following the perceptron, ADALINE was developed by Bernard Widrow and Ted Hoff at Stanford University, and stands for Adaptive Linear Neuron (later renamed Adaptive Linear Element). Like the perceptron, it was a single layer network.

Unlike the perceptron, it introduced a linear combination of inputs that calculated a continuous output before making a final decision. More importantly, it introduced a new learning rule (often associated with the Widrow-Hoff learning rule or Least Mean Squares) that adjusted its weights based on minimizing the continuous error, rather than just reacting to classification mistakes. The ADALINE machine was built using custom electronic components, including electrochemical cells called "memistors," to physically house and demonstrate the adaptive neural network circuit.

### *Why it matters for what comes next*
ADALINE's idea of minimizing a continuous error is the ancestor of gradient descent on a loss function. The Widrow-Hoff rule is a single-layer special case of the weight update that backpropagation later extends to many layers. It was still a single layer, so it had the same linear limits as the perceptron.

## *AI Winter*
A critical turning point in AI history was the publication of the 1969 book *Perceptrons* by mathematicians Marvin Minsky and Seymour Papert.

Minsky and Papert rigorously analyzed the single-layer perceptron using geometry and linear algebra. They mathematically proved that a single-layer network is strictly limited to drawing a linear boundary (a straight line or flat hyperplane) to separate classes of data.

The most famous example they used to prove this was the XOR (Exclusive OR) logical operator:

* An XOR gate returns true (1) if either of its two inputs is true, but returns false (0) if both are true or both are false.

* When you plot the inputs and outputs of an XOR gate on a 2D graph, the points representing 1s and 0s are diagonally opposite each other.

* Try as you might, you cannot draw a single straight line that cleanly separates the 1s from the 0s. Because a single-layer perceptron can only draw linear boundaries, it completely fails to solve XOR.

Because Minsky and Papert were highly influential in the computer science community, their mathematical proof convinced most researchers that neural networks were a dead end—incidental toys that couldn't handle complex, non-linear real-world logic.

This led to a severe backlash: funding dried up, academic institutions cut research programs, and the field entered a multi-decade stagnation period known as the First AI Winter. Neural network research didn't truly recover until the 1980s, when researchers popularized multi-layer networks and the backpropagation algorithm (allowing networks to stack layers and learn non-linear boundaries by curving them through hidden layers).

### *Why it matters for what comes next*
The winter made clear what was missing: hidden layers to learn non-linear boundaries, and a way to train them. It also set a pattern that repeats in this timeline: hype, then limits, then funding drying up, then progress from a small group of researchers who kept working. The answer to the training problem is backpropagation.

## *Backpropagation*
Published in 1974 by Paul Werbos, building on the reverse-mode automatic differentiation work of Seppo Linnainmaa (1970). It became widely known in 1986, when Rumelhart, Hinton and Williams popularized it for training multi-layer networks (see the Multilayer Perceptron section below).

This is what pulled AI research back from stagnation, after the AI Winter. Minsky and Papert proved that single layer perceptrons couldn't solve non-linear problems, and, to move past single layers, networks had to have hidden layers.

Stacking hidden layers, however, created a new problem: **how do you train them?**

Backpropagation is short for *backward propagation of errors*, and is the **foundational mathematical algorithm used to train multi-layer neural networks**. 

Before backpropagation, researchers didn't have a way to figure out how much individual weights deep inside a multi-layer network contributed to a final mistake. If a network with multiple hidden layers made an error, changing the weights randomly or adjusting only the final output layer wasn't enough to solve complex, non-linear problems.

![Backpropagation](../images/backpropagation.png)

In his PhD dissertation at Harvard, Paul Werbos was the first to describe the application of the mathematical chain rule of calculus to **systematically calculate gradients backward through a multi-layer network**. This allowed the network to **evaluate errors at the output and propagate the error gradients through the network's layers backwards, from the output layer to the inputs layer**. 

*ATTENTION:* Paul Werbos's paper was primarily focused on applied maths, statistics and dynamic systems. He showed that applying the calculus chain rule backward through multiple layers of a computational graph allows you to calculate exact derivatives, the error gradients, efficiently. After the beginning of the AI winter, Werbos framed his dissertation around general social science forecasting and regression rather than building practical AI systems. He discovered and formulated the mathematical algorithm for multi-stage systems. The first application of this algorithm in AI was the Multi-layer perceptron.

### *Why it matters for what comes next*
Backpropagation made it possible to train networks with hidden layers, and it is still the algorithm used to train every model in the rest of this timeline, from CNNs to the Transformer. It also exposes the problem that deeper stacks bring, vanishing gradients, which comes up again in the sections below. The next step was to apply it to different kinds of data: sequences first, then images.

## *Recurrent Neural Networks (RNNs) and the Path to Memory*
While backpropagation and multi-layer perceptrons solved the issue of processing static, non-linear data, researchers still needed a way to process sequential data, such as text, speech, or time series. To do this, they introduced loops into the network architectures, allowing information to persist.

### *The Hopfield Network (1982)* *
Before modern RNNs processed time series, physicist John Hopfield developed the **Hopfield Network** in 1982. This was an early form of a recurrent neural network designed to act as an associative memory system. 
Unlike a standard feedforward network where data moves strictly in one direction, a Hopfield Network's connections are bidirectional, and every neuron is connected to almost every other neuron. Using binary neurons (firing or not-firing), the network updates iteratively until it settles into a stable state, effectively "recalling" a complete memory from a partial or corrupted input.

### *The Boltzmann Machine (1985)* *
Building upon the associative memory concepts of the Hopfield Network, Geoffrey Hinton and Terrence J. Sejnowski developed the **Boltzmann Machine** in 1985. Named after Austrian scientist Ludwig Boltzmann, it is also a type of recurrent neural network using binary neurons with bidirectional connections. However, it introduced stochastic (random) mechanics and hidden units, allowing the network to learn underlying probability distributions of complex datasets.

### *The Multilayer Perceptron (1986) & The Simple RNN (1986-1990)*
The year 1986 was a massive turning point. 
First, **David Rumelhart, Geoffrey Hinton, and Ronald Williams** formally proposed the **Multilayer Perceptron (MLP)**. By popularizing backpropagation and using non-linear but differentiable activation functions (instead of the perceptron's binary step function), they proved that neural networks could successfully learn non-linear boundaries.

In the same period, the simple **Recurrent Neural Network (RNN)** architectures were formalized: Michael Jordan (1986) fed the network's output back in as input, and Jeffrey Elman (1990) fed back the hidden state. The mechanism described below is the Elman version.
- **The Goal:** To improve the memory of a network when working with sequential data. 
- **The Mechanism:** Instead of just passing inputs forward, an RNN uses the output of its hidden neurons from the previous time step as an additional input for the current time step. Because it generates a hidden state as a function of the previous hidden state and the current input, it inherently possesses a form of short-term memory.

### *LSTMs (Long Short-Term Memory) (1997)*
While standard RNNs were a breakthrough, they had a critical flaw: the **vanishing gradient problem**. When processing long sequences, the gradients used to update the weights would exponentially shrink, making it nearly impossible for the network to remember information from earlier in the sequence.

To solve this, Sepp Hochreiter and Jürgen Schmidhuber introduced the **Long Short-Term Memory (LSTM)** network in 1997. 
LSTMs built directly upon the RNN architecture but introduced a complex "gating" mechanism. These gates explicitly controlled what information the network should keep, forget, or output at each step, partially solving the vanishing gradient problem and cementing LSTMs as the standard for sequence modeling for decades.

### *Why it matters for what comes next*
RNNs and LSTMs gave networks a memory and made it possible to model sequences such as text and speech. LSTMs stayed the standard for sequence modeling until the Transformer. However, they process one step at a time, which makes them slow to train and limits how far back they can reliably remember. These problems return in the seq2seq and attention sections. Before that, the timeline follows the other main branch, images, with CNNs.

## *CNNs - Convolutional Neural Networks*

Multilayer perceptrons and backpropagation made it possible to train networks with hidden layers, but images exposed a serious limitation of the MLP. CNNs were created to fix it.

### *The problem: MLPs don't scale to images*
In an MLP, every neuron in a layer is connected to every input. That causes two problems when the input is an image:
- **Too many weights:** a small 28x28 grayscale image already has 784 inputs. A 224x224 color image has 150,528 (224 x 224 x 3). A first layer with just 1,000 neurons would need roughly 150 million weights, which is slow to train and easy to overfit, especially with the little data and compute available in the 1980s.
- **No notion of space:** an MLP sees the input as a flat list of numbers. Neighboring pixels are treated like any other pair of pixels, and if you shuffled all the pixels in the same way for every image, the MLP would learn just as well. It also has no way to know that a "7" in the top-left corner is the same "7" in the bottom-right corner, so it has to relearn the same pattern for every position.

Images have structure that an architecture should exploit: nearby pixels are related, and the same patterns (edges, corners, textures) appear in different places.

### *Biological inspiration: Hubel and Wiesel (1959-1962)* *
Once again, the brain provided the idea. David Hubel and Torsten Wiesel recorded the activity of single neurons in the visual cortex of cats while showing them different patterns of light. They found that:
- **Simple cells** respond to edges with a specific orientation, in a specific small region of the visual field (a *receptive field*);
- **Complex cells** respond to the same kind of edge, but are less sensitive to its exact position;
- Together, they form a hierarchy: simple features (edges) are combined into more complex ones (shapes, objects) in later stages.

They received the Nobel Prize in Physiology or Medicine in 1981 for this work.

### *The Neocognitron (1980)* *
Kunihiko Fukushima turned the Hubel and Wiesel findings into a computational model: the **Neocognitron**. It stacked alternating layers of "S-cells" (feature detectors, like simple cells) and "C-cells" (which tolerate small shifts in position, like complex cells). This is the direct ancestor of the convolution and pooling layers used today.

It had one big limitation: it was not trained with backpropagation, but with self-organizing rules, so it was hard to make it work well on real tasks.

### *LeNet (1989-1998)*
The missing piece was put together by **Yann LeCun** and his colleagues at AT&T Bell Labs. In 1989 they combined the convolutional structure with backpropagation to recognize handwritten ZIP code digits for the US Postal Service. The architecture was later refined into **LeNet-5** (1998), which was used commercially to read handwritten digits on bank checks.

The key idea was to build assumptions about images directly into the architecture, using three principles:
- **Local receptive fields:** each neuron looks only at a small patch of the previous layer (for example 5x5 pixels), instead of at the entire image.
- **Weight sharing:** the same small set of weights (a *filter* or *kernel*) is slid across the entire image. The same pattern is detected wherever it appears, and the number of weights drops dramatically.
- **Pooling (subsampling):** after detecting features, the resolution is reduced by summarizing small regions (for example, keeping the maximum value). This makes the network less sensitive to small shifts and distortions, and reduces computation.

A convolution is a small filter that slides over the image. At each position it multiplies the pixels by the filter's weights and sums the result, producing one value of an output *feature map*. Each filter learns, through backpropagation, to detect one kind of pattern. A typical CNN is then a stack of these blocks:

**Input image → Convolution → Activation → Pooling → (repeat) → Fully connected layers → Output**

Early layers learn simple patterns (edges, corners) and deeper layers combine them into more complex ones (shapes, parts of objects), which is the same hierarchy found by Hubel and Wiesel.

### *Why it took so long to take off*
Despite working well on digits, CNNs stayed a niche approach through the 1990s and 2000s. Training deep networks needed far more data and computing power than was available, and other methods, such as Support Vector Machines (SVMs) with hand-designed features, were easier to use and performed just as well on the benchmarks of the time. This changed in 2012, when **AlexNet** won the ImageNet competition by a large margin using a CNN trained on GPUs. That moment is covered in the deep learning revival section below.

### *Why it matters for what comes next*
CNNs showed that **putting the right assumptions about the data into the architecture** (locality and shared weights for images) makes learning far more efficient. Sequences like text needed a different kind of structure, which is where the story goes next: from RNNs and LSTMs, to attention, and finally to the Transformer, which makes much weaker assumptions about structure and learns it from data.

## *The deep learning revival (2006-2012)*

By the 1990s, backpropagation, CNNs and LSTMs all existed, yet neural networks were far from mainstream. This section explains why they were sidelined for roughly fifteen years, and what changed to bring them back.

### *Why neural networks fell out of favor (1990s-2000s)*
- **Deep networks were hard to train:** stacking many layers meant gradients vanished (the same problem that motivated LSTMs) or exploded as they were propagated backwards, and weights initialized randomly often got stuck in poor solutions. In practice, networks with more than a couple of hidden layers performed worse than shallow ones.
- **Not enough data or compute:** training large networks on the CPUs of the time was slow, and there were no large labeled datasets to justify the effort.
- **Better alternatives for the time:** methods like Support Vector Machines (SVMs) and random forests, combined with hand-designed features, were easier to train, had stronger theory behind them and won most benchmarks.

A small group of researchers kept working on neural networks anyway, most notably Geoffrey Hinton, Yann LeCun and Yoshua Bengio. They later shared the 2018 Turing Award for it.

### *Deep Belief Networks (2006)*
In 2006, Geoffrey Hinton and his collaborators showed a way to train deep networks: **greedy layer-wise pretraining**. Instead of training all layers at once with backpropagation from random weights, each layer was trained one at a time, unsupervised, as a **Restricted Boltzmann Machine (RBM)**, a simplified version of the Boltzmann Machine from earlier in this timeline. The stacked result is called a **Deep Belief Network**. The weights found this way were then used as a good starting point, and the whole network was fine-tuned with backpropagation.

It worked because it gave backpropagation a good initialization, avoiding the bad solutions that made deep networks fail. The papers also helped popularize the name **deep learning**, and the results got the field's attention again.

Pretraining turned out to be a temporary fix. Within a few years, better initialization schemes (Glorot and Bengio, 2010) and the **ReLU** activation function (Nair and Hinton, 2010) made it possible to train deep networks directly with backpropagation. ReLU is simply `max(0, x)`: unlike sigmoid or tanh, its gradient does not shrink for positive inputs, so it eases the vanishing gradient problem.

### *Data and GPUs*
Two other ingredients arrived at the same time:
- **Big labeled datasets:** in 2009, Fei-Fei Li and her team released **ImageNet**, with millions of labeled images in thousands of categories. It came with the annual ImageNet challenge (ILSVRC), starting in 2010, which asked researchers to classify images into 1,000 categories and provided a common benchmark to compare approaches.
- **GPUs:** graphics cards were built to do many simple operations in parallel, which is exactly what neural network training needs (large matrix multiplications). NVIDIA released CUDA in 2007, making GPUs programmable for general computing, and researchers such as Raina, Madhavan and Ng (2009) showed they could speed up training of large networks by an order of magnitude or more.

### *Speech recognition (2009-2012)* *
The first big commercial success of the revival was speech. Hinton's group worked with Microsoft, Google and IBM to replace parts of the existing speech recognition systems with deep neural networks, and obtained significant error reductions. Within a few years, deep networks became the standard approach in the industry.

### *AlexNet (2012)*
The turning point was the 2012 ImageNet challenge. Alex Krizhevsky, Ilya Sutskever and Geoffrey Hinton, at the University of Toronto, entered a deep CNN, later known as **AlexNet**. It reached a top-5 error of about 15.3%, while the second-best entry, which used traditional hand-designed features with SVMs, had about 26.2%. A gap that large made it impossible to ignore.

AlexNet was essentially a bigger LeNet (5 convolutional and 3 fully connected layers, around 60 million parameters), made trainable by the ingredients above:
- Trained on **two GPUs** for about a week;
- Used **ReLU** activations to train faster;
- Used **dropout**, which randomly turns off neurons during training so the network doesn't rely too much on any single one, to reduce overfitting;
- Used **data augmentation** (random crops, flips) to artificially enlarge the training set.

### *Aftermath*
After 2012, almost every competitive ImageNet entry was a CNN, and each year's winners were deeper than the last (VGG and GoogLeNet in 2014, ResNet in 2015). Companies started investing heavily in deep learning, and researchers began applying it to other areas, including language, which is where the story goes next: how to turn words into numbers a neural network can work with.

### *Why it matters for what comes next*
The revival gave the field the three ingredients it was missing: data (ImageNet), compute (GPUs) and better training methods (initialization, ReLU, dropout). After 2012, neural networks became the default approach for vision and speech, and researchers turned to language, which first needed a good way to represent words as numbers.

## *Word embeddings*

Neural networks only work with numbers. Images are already grids of numbers, but text is not. Before neural networks could handle language well, researchers needed a good way to turn words into numbers. Word embeddings are that answer, and they became the standard input to language models from 2013 onwards.

### *The problem: how do you represent a word?*
The simplest approach is **one-hot encoding**: give each word in the vocabulary an index, and represent it as a vector with a 1 in that position and 0 everywhere else. With a vocabulary of 50,000 words, every word becomes a vector of 50,000 numbers, with a single 1 in it. This has two problems:
- **Huge and sparse:** the vectors are very large and almost entirely zeros;
- **No notion of meaning:** every pair of words is equally different from each other. "cat" is exactly as far from "dog" as it is from "refrigerator", so a network cannot reuse what it learned about one word for similar ones.

Other classic approaches, like **bag of words** and **TF-IDF**, count how often words appear in a document. They are useful for search and classification, but they throw away word order and still don't capture that "good" and "great" are related.

### *The idea: you shall know a word by the company it keeps*
The key insight comes from linguistics, not computer science. The **distributional hypothesis** (Zellig Harris, 1954, popularized by J. R. Firth in 1957 with the phrase *"You shall know a word by the company it keeps"*) says that words that appear in similar contexts tend to have similar meanings. "Coffee" and "tea" both show up near "drink", "hot", "cup" and "morning", so they should be close to each other.

An early application of this idea was **Latent Semantic Analysis** (1990), which took a large table of word counts per document and compressed it with linear algebra (SVD) into a few hundred dimensions. Each word ended up as a short, dense vector, and similar words got similar vectors.

The goal of word embeddings is the same: represent each word as a **short, dense vector** (usually 100 to 300 numbers) where **similar words are close together** in the vector space.

### *Bengio's neural language model (2003)*
Yoshua Bengio and colleagues proposed learning the vectors with a neural network. Their **Neural Probabilistic Language Model** predicted the next word given the previous few words. Each input word was first mapped to a vector, and these vectors were **learned together with the rest of the network by backpropagation**. The vectors were a by-product: to predict the next word well, the network had to place words used in similar ways close to each other.

This showed that embeddings could be learned from raw text, with no labels. The model was too slow to train on large amounts of text at the time, so the idea took about ten years to become popular.

### *word2vec (2013)*
In 2013, Tomas Mikolov and his colleagues at Google published **word2vec**, which made the idea fast and practical. The trick was to simplify the model: remove the expensive parts, and use a very shallow network (one hidden layer, no non-linearity), so that it could be trained on billions of words in hours instead of weeks. It came in two variants:
- **CBOW (Continuous Bag of Words):** predict a word from the words around it;
- **Skip-gram:** predict the surrounding words from a single word.

Neither of the prediction tasks is the actual goal. After training, the prediction layer is discarded and the **weights of the hidden layer are the embeddings**. Training tricks like **negative sampling** (only updating a few random "wrong" words instead of the whole vocabulary at each step) made it fast.

What got everyone's attention was that the vectors captured relationships as directions in space. The famous example:

**vector("king") - vector("man") + vector("woman") ≈ vector("queen")**

Similar patterns were found for countries and capitals (Paris - France + Italy ≈ Rome) and verb tenses. These examples are often shown in their best light, and the results are not always this clean, but they made it clear that the vectors had captured real structure about language.

### *GloVe (2014)* *
Researchers at Stanford (Pennington, Socher and Manning) proposed **GloVe**, which arrives at similar vectors by a different route: instead of sliding a window over the text and predicting words, it first counts how often each pair of words appears together across the whole corpus, then fits vectors to those counts. In practice, it performs similarly to word2vec, and pre-trained GloVe vectors were widely downloaded and used.

### *What an embedding layer is*
Inside a neural network, an embedding layer is simply a **lookup table**: a matrix with one row per word in the vocabulary, and one column per dimension. Looking up a word's row is mathematically the same as multiplying its one-hot vector by this matrix. The values in the matrix are weights, and they can either be:
- **Pre-trained** (for example, downloaded from word2vec or GloVe) and reused for a new task, which was very common in 2013-2016, especially with small datasets;
- **Learned from scratch** together with the rest of the network, as in Bengio's model.

Every model that comes later in this timeline starts with an embedding layer, including the Transformer.

### *Limitations*
- **One vector per word:** the word "bank" gets the same vector in "river bank" and "bank account". Word embeddings have no way to use the context around the word to tell the meanings apart. Fixing this required models that produce a different vector for a word depending on the sentence around it, which the attention mechanism and the Transformer made possible.
- **Unknown words:** words that were not in the training vocabulary have no vector at all.

### *Why it matters for what comes next*
Word embeddings gave neural networks a good way to read text. The next step was to use these vectors as the input of an LSTM, to process whole sentences and produce new ones, such as in machine translation. That is the sequence-to-sequence model.

## *Seq2seq*

By 2014, there were LSTMs to process sequences and word embeddings to turn words into vectors. The remaining question was how to build a model that **reads a whole sequence and produces a different sequence**, possibly of a different length. The answer was the **sequence-to-sequence (seq2seq)** model, introduced in the paper [*Sequence to Sequence Learning with Neural Networks*](https://arxiv.org/abs/1409.3215) by Ilya Sutskever, Oriol Vinyals and Quoc V. Le at Google (2014).

### *The problem: input and output with different lengths*
Most of the models seen so far need inputs and outputs of a fixed shape: an MLP or a CNN takes a fixed-size vector or image, and a standard RNN produces one output per input step. Many important tasks don't fit this:
- **Machine translation:** "I love you" (3 words) becomes "Je t'aime" (2 words), and "the black cat" becomes "le chat noir", with the adjective moving after the noun. The output length is not known beforehand, and word order can change between languages.
- **Summarization**, **question answering** and **chatbots** have the same issue: a variable-length text goes in, and a different variable-length text comes out.

At the time, the best machine translation systems were **statistical machine translation (SMT)**, built from many separate hand-engineered components (phrase tables, alignment models, language models, reordering rules) that were tuned individually. Before them, there were systems based on handwritten linguistic rules. Both required a lot of manual work for each language pair.

### *The idea: encoder and decoder*
The paper proposed using two LSTMs, one after the other:
1. **Encoder:** reads the input sentence one word at a time (as embeddings), and updates its hidden state at each step. After the last word, the final hidden state is a fixed-size vector, often called the **context vector** or "thought vector", that is meant to summarize the entire sentence.
2. **Decoder:** another LSTM that starts from the context vector and generates the output sentence one word at a time. Each word it produces is fed back as the input to the next step, until it generates a special end-of-sentence token (`<EOS>`), which tells it to stop.

**Input sentence → Encoder LSTM → context vector → Decoder LSTM → Output sentence**

The two networks are trained **together, end to end**, with backpropagation, on pairs of sentences (for example, English and French). No hand-designed components are needed: the model learns alignment, reordering and vocabulary from the data.

### *Training and generating*
- **During training:** the decoder is given the correct previous word at each step, instead of its own prediction. This is called **teacher forcing**, and it makes training faster and more stable.
- **During generation:** the correct output is not available, so the decoder uses its own predictions. Instead of always picking the single most likely word at each step, a **beam search** keeps several candidate sentences open at the same time, and picks the best at the end.

### *The results*
On the WMT'14 English-to-French translation benchmark, an ensemble of deep LSTMs reached a BLEU score of 34.8, higher than the 33.3 of a strong phrase-based SMT system. This was the first time a purely neural approach, with almost no language-specific engineering, beat a well-tuned SMT system on a large translation task, and it started the field of **neural machine translation**.

The paper also reported a curious trick: **reversing the order of the words in the input sentence** (but not the output) improved the results significantly. By doing so, the first words of the input end up close to the first words of the output, which makes it easier for the network to learn the connection between them.

### *Cho et al. (2014)* *
In the same year, Kyunghyun Cho and colleagues (Yoshua Bengio's group) proposed a very similar encoder-decoder with recurrent networks, in [*Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine Translation*](https://arxiv.org/abs/1406.1078). They used it to score phrases inside an existing SMT system, instead of replacing it. This work also introduced the **Gated Recurrent Unit (GRU)**, a simpler alternative to the LSTM with fewer gates.

### *Beyond translation*
The encoder-decoder pattern turned out to be general: it works whenever you can read something in and write something out.
- **Image captioning:** a CNN as the encoder, and an LSTM as the decoder that writes the description (Vinyals et al., 2015). This connects the two parts of this timeline.
- **Conversational models**, **summarization** and **speech recognition** were also tackled with variations of it.

### *Limitations*
The weak point of the design is the **fixed-size context vector**. The encoder must compress the whole input, whether it has 3 words or 60, into the same number of values, and the decoder has access to nothing else. In practice:
- **Quality drops with long sentences:** details at the beginning of a long input tend to get lost by the time the encoder reaches the end;
- **Sequential processing:** both networks process one word at a time, so they cannot be parallelized across the sequence and are slow to train on large datasets.

### *Why it matters for what comes next*
Seq2seq set the encoder-decoder structure that the Transformer still uses today. The bottleneck of the single context vector motivated the next idea: letting the decoder look back at **all** of the encoder's states, instead of only the final one. That is the attention mechanism.

## *Attention*

Seq2seq had a clear weak point: the decoder only saw a single fixed-size vector summarizing the whole input. Attention fixed it by letting the decoder **look back at the entire input at every step**, and focus on the parts that matter for the word it is generating.

### *The problem: the context vector bottleneck*
In the seq2seq model, whether the input sentence has 5 or 50 words, the encoder squeezes it into the same fixed-size vector. Information from long sentences gets lost, and translation quality drops as sentences get longer. Intuitively, it is like asking a human translator to read a whole paragraph once, memorize it, and then translate it without looking at it again.

### *Bahdanau attention (2014)*
The solution came from Dzmitry Bahdanau, Kyunghyun Cho and Yoshua Bengio, in the paper [*Neural Machine Translation by Jointly Learning to Align and Translate*](https://arxiv.org/abs/1409.0473) (2014, published at ICLR 2015). The idea is to stop relying on a single vector:
1. **The encoder keeps all of its states.** Instead of just the final hidden state, it keeps one vector per input word. It reads the sentence in both directions (a *bidirectional* RNN), so each vector has information about the words before and after it.
2. **At each output step, the decoder computes a score for each input word.** A small neural network takes the decoder's current state and each encoder state, and outputs a number saying how relevant that input word is right now.
3. **The scores are turned into weights.** A softmax makes them positive and sum to 1, so they can be read as "how much attention to pay" to each input word.
4. **A new context vector is built at each step.** It is the weighted sum of all encoder states, so it changes depending on which word is being generated.

For example, when generating the French word for "black" in "the black cat", most of the weight goes to the encoder state of "black", and not to "the" or "cat".

All of these steps are differentiable, so the alignment between input and output words is **learned together with the rest of the network by backpropagation**, without anyone telling the model which words correspond to each other. When the weights were plotted as a heatmap, they showed sensible alignments between the two languages, including reordered words. The paper also showed that translation quality no longer fell for long sentences.

### *Luong attention (2015)*
Minh-Thang Luong, Hieu Pham and Christopher Manning simplified and extended the idea in [*Effective Approaches to Attention-based Neural Machine Translation*](https://arxiv.org/abs/1508.04025). Their main contributions were simpler scoring functions, including the **dot product** between decoder and encoder states, and a "local" variant that only looks at a window of input words. The dot-product score is the one that survived into the Transformer.

### *Attention in other tasks* *
Attention was not limited to text. In *Show, Attend and Tell* (Xu et al., 2015), an image captioning model looked at different regions of the image while generating each word of the caption, which connects the CNN and attention parts of this timeline.

### *Attention at scale: Google Translate (2016)*
In 2016, Google released **GNMT** (Google Neural Machine Translation), a deep LSTM encoder-decoder with attention, and replaced its phrase-based translation system with it in Google Translate. It was one of the first large-scale neural systems in production, and it significantly reduced translation errors compared to the previous system. It was also expensive: very deep LSTMs trained on many GPUs for a long time.

### *The remaining problem: recurrence*
Attention fixed the bottleneck, but the models were still built on RNNs, with two problems left:
- **Sequential computation:** an LSTM has to process word 1 before word 2, and word 2 before word 3. This cannot be parallelized across the sequence, so training is slow, no matter how many GPUs are available;
- **Long paths between words:** for information to travel from the first word to the last, it has to pass through every step in between, and even with LSTM gates it can fade.

Researchers tried to get around recurrence with convolutions, which are naturally parallel. **ByteNet** (Kalchbrenner et al., 2016) and **ConvS2S** (Gehring et al., Facebook, 2017) used stacks of CNN layers for sequence modeling, and trained faster than RNNs. But in a CNN, a word only sees its neighbors in each layer, so relating distant words requires many stacked layers.

The natural question was whether attention could be the **only** mechanism, with the recurrence removed altogether.

### *Why it matters for what comes next*
Attention removed the fixed-size bottleneck and showed that a model can learn which parts of the input to focus on at each step. It still ran on top of RNNs, which kept training slow and sequential. The natural next question was whether attention could be the only mechanism, which is what the Transformer answered.

## *Attention is all you need*

In June 2017, a team at Google published [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762) (Vaswani, Shazeer, Parmar, Uszkoreit, Jones, Gomez, Kaiser and Polosukhin; presented at NeurIPS 2017). It proposed the **Transformer**, an architecture with no recurrence and no convolutions, built entirely from attention and simple feed-forward layers. It is the end point of this timeline and the foundation of almost all modern language models.

### *The key idea: self-attention*
Previous attention connected two different sequences: the decoder attended to the encoder's states. **Self-attention** applies the same mechanism within a single sequence: every word looks at every other word in the same sentence, and builds a new representation of itself as a weighted mix of all of them. In "The animal didn't cross the street because it was too tired", self-attention lets the representation of "it" draw from "animal".

Each word is turned into three vectors, using learned weight matrices:
- **Query:** what this word is looking for;
- **Key:** what this word offers to be matched against;
- **Value:** the information this word passes on if it is matched.

An analogy for software engineers is a **soft dictionary lookup**: the query is compared against all the keys, and instead of returning the single value of the best match, it returns a blend of all values, weighted by how well each key matched. The comparison is the dot product from Luong attention, scaled to keep the numbers stable (dividing by the square root of the key dimension):

**Attention(Q, K, V) = softmax(Q·Kᵀ / √d) · V**

Because this is a handful of matrix multiplications, **all positions are processed at the same time**, and any two words are connected directly, in a single step, however far apart they are.

### *The architecture*
- **Multi-head attention:** instead of one attention operation, the model runs several in parallel (eight in the paper), each with its own weights, so that each "head" can focus on a different kind of relationship (for example, grammar, or which noun a pronoun refers to). Their outputs are combined;
- **Positional encoding:** since there is no recurrence, nothing tells the model the order of the words. The paper adds a vector to each word embedding that encodes its position (using sine and cosine functions of different frequencies);
- **Feed-forward layers:** after attention, each position goes through a small two-layer network, applied independently to each word;
- **Residual connections and layer normalization:** around each block, to keep deep stacks trainable. This follows the ideas that made ResNets work;
- **Encoder-decoder structure:** the same shape as seq2seq, with a stack of 6 encoder layers and 6 decoder layers. The decoder has an extra attention block over the encoder's output (the Bahdanau/Luong attention), and its self-attention is masked, so each word can only see the words before it, since the future words are not available when generating.

### *Results*
On the WMT 2014 translation benchmarks, the Transformer set new state-of-the-art results: 28.4 BLEU for English to German (more than 2 points above the previous best, including ensembles) and 41.8 for English to French. It reached them with a small fraction of the training cost of previous models, since it could use GPUs much more efficiently: the big model trained in 3.5 days on eight GPUs.

### *Why it won*
- **Parallelism:** training no longer depends on processing words one by one, so it scales with more hardware. This is what later made it practical to train on huge amounts of data;
- **Direct long-range connections:** the path between any two words is a single attention step, instead of many recurrent steps;
- **Cost:** attention compares every word with every other word, so compute and memory grow with the **square** of the sequence length. This is its main trade-off, and a reason why long inputs are expensive.

The title is reportedly a nod to the Beatles song *All You Need Is Love*.

### *Why it matters for what comes next*
This is where this timeline ends, but the story continues. In 2018, the Transformer was used to build large models pre-trained on huge amounts of text, such as **BERT** (encoder only) and **GPT** (decoder only), then scaled up to GPT-2 and GPT-3, and finally to chat assistants like ChatGPT. The rest of this repository goes through the building blocks of these models, from neurons and weights to backpropagation, embeddings and attention.
