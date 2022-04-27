Bluebrain Models
================

This module contains classes and tools for analyzing models from the blue brain project using the analyses in analysis-core and analysis-library.
Please read the README of analysis-core first to understand the purpose of these libraries more broadly.

Why use it?
-----------

When you construct an `Analysis` using `analysis_core` you may make a model class from scratch for your given model and analysis situation. However, this may require you to reimplement functionality already done previously for other measurements and circuits. By creating an instance of CircuitModel or a custom subclass of it, you can benefit from all the previously implemented functionality, and only need to implement what is new for your usecase.

Once you have done what you need for your usecase, please make a pull request to integrate the functionality into the main CircuitModel class! This way, CircuitModel can be used for any existing analysis with any existing circuit.


CircuitModel
------------

An extensible scaffold for analyzing bluebrain circuits. Its existing functionality supports a variety of measurements on a variety of circuits. For measurements or circuits not yet supported, it can be easily extended by passing callbacks or subclassing. (see "examples/Extending Circuit Models.ipynb").

It's _circuit attribute contains the bluepy.Circuit instance for the circuit, and so you can always fall back on your knowledge of bluepy.


AtlasModel
----------

An extensible scaffold for analyzing bluebrain atlases.
As with the CircuitModel it supports many atlases and measurements already, and can be extended with callbacks or subclassing.




