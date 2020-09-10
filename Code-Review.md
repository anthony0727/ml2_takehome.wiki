
## Pytorch Eager Mode vs Script Mode

[[img/torchscript.png]]

TorchScript a representation of a PyTorch model that can be understood, compiled and serialized by the TorchScript compiler.

1. TorchScript code can be invoked in its own interpreter, which is basically a restricted Python interpreter. This interpreter does not acquire the Global Interpreter Lock, and so many requests can be processed on the same instance simultaneously.
2. This format allows us to save the whole model to disk and load it into another environment, such as in a server written in a language other than Python
3. TorchScript gives us a representation in which **we can do compiler optimizations on the code** to provide more efficient execution
4. TorchScript allows us to **interface with many backend/device runtimes** that require a broader view of the program than individual operators.

## PYTORCH C++ API

C++ API can roughly be divided into five parts:

* ATen: The foundational tensor and mathematical operation library on which all else is built;

* Autograd: Augments ATen with automatic differentiation;

* **C++ Frontend(Libtorch)**: High level constructs for training and evaluation of machine learning models;

* TorchScript: An interface to the TorchScript JIT compiler and interpreter;

* C++ Extensions: A means of extending the Python API with custom C++ and CUDA routines.

## What is Libtorch?

The TorchScript C++ API is used to interact with pytorch generated models and the TorchScript execution engine, including:

* Loading serialized TorchScript models saved from Python
* Doing **simple model modifications** if needed (e.g. pulling out submodules)
* Constructing the input and doing **preprocessing** using C++ Tensor API(예를 들어 custom operation 구현)

PyTorch's C++ frontend(Libtorch) was designed with the idea that the Python frontend is great, and should be used when possible; but in some settings, **performance and portability** requirements make the use of the Python interpreter infeasible. For example, **Python is a poor choice for low latency, high performance or multithreaded environments**, such as video games or production servers. The goal of the C++ frontend is to address these use cases, while not sacrificing the user experience of the Python frontend.

As such, the C++ frontend has been written with a few philosophical goals in mind:

* Closely model the Python frontend in its design, naming, conventions and functionality. 

* Prioritize flexibility and user-friendliness over micro-optimization.

**Python is not necessarily slower than C++! The Python frontend calls into C++ for almost anything computationally expensive.**

## Code Review

```c++
struct Lenet5Impl : nn::Module
{
public:
  Lenet5Impl()
      : c1(nn::Conv2dOptions(1, 6, /*kernel_size=*/{5, 5}).padding({2, 2})),
        c3(nn::Conv2dOptions(6, 16, /*kernel_size=*/{5, 5})),
        c5(nn::Conv2dOptions(16, 120, /*kernel_size=*/{5, 5})),
        f6(120, 84),
        output(84, 10)  
  {
    // explicitly register submodules
    register_module("c1", c1);
    register_module("c3", c3);
    register_module("c5", c5);
    register_module("f6", f6);
    register_module("output", output);
  }

  Tensor forward(Tensor x)
  {
    x = max_pool2d(relu(c1(x)), {2, 2}, {2, 2});
    x = max_pool2d(relu(c3(x)), {2, 2}, {2, 2});
    x = relu(c5(x));
    x = x.view({x.size(0), -1});
    x = relu(f6(x));
    x = log_softmax(output(x), /*dim=*/1);

    return x;
  }

  nn::Conv2d c1, c3, c5;
  nn::Linear f6, output;
};
TORCH_MODULE(Lenet5);
```

**Module Ownership**

*passing by value vs reference*

The ownership model refers to the way modules are stored and passed around.

In Python, objects are always allocated dynamically (on the heap). you can largely forget about where objects live and how they get referenced.

For modules in the C++ frontend, we have the option of using either value semantics or reference semantics(`std::shared_ptr`).

For many reasons, Lenet5 is implemented in reference semantics.

In order to use the `conv` and `linear` submodule, we want to store it directly in our class. 
However, we also want the module base class to know about and have access to this submodule. i.e, We need shared ownership.

Both the `torch::nn::Module` class and concrete `Lenet5` class require a reference to the submodule

`TORCH_MODULE`(a macro, module holder) defines(generates) the actual `Lenet5` class. A wrapper of `Lenet5Impl`.

The serialization API (torch::save and torch::load) only supports module holders (or plain shared_ptr).


---
## Misc. TL;DR
---
## Torchserve

![](https://user-images.githubusercontent.com/880376/83180095-c44cc600-a0d7-11ea-97c1-23abb4cdbe4d.jpg)

### Terminology:
* **Frontend**: The request/response handling component of TorchServe. This portion of the serving component handles both request/response coming from clients and manages the lifecycles of the models.
* **Model Workers**: These workers are responsible for running the actual inference on the models. These are actual running instances of the models.
* **Model**: Models could be a `script_module` (JIT saved models) or `eager_mode_models`. These models can provide custom pre- and post-processing of data along with any other model artifacts such as state_dicts. Models can be loaded from cloud storage or from local hosts.
* **Plugins**: These are custom endpoints or authz/authn or batching algorithms that can be dropped into TorchServe at startup time.
* **Model Store**: This is a directory in which all the loadable models exist.

## Reference

Skeleton Code:
* https://github.com/pytorch/examples/tree/master/cpp/dcgan
* https://github.com/pytorch/examples/tree/master/cpp/mnist

Libtorch:
* https://pytorch.org/cppdocs/api/program_listing_file_torch_csrc_api_include_torch_nn_modules_conv.h.html?highlight=torch_module
* https://pytorch.org/tutorials/advanced/cpp_frontend.html

Skeleton Code:
* https://github.com/pytorch/examples/tree/b9f3b2ebb9464959bdbf0c3ac77124a704954828/cpp/dcgan
* https://github.com/pytorch/examples/tree/b9f3b2ebb9464959bdbf0c3ac77124a704954828/cpp/mnist

Pytorch & Torchscript & Libtorch:
* https://pytorch.org/tutorials/beginner/Intro_to_TorchScript_tutorial.html
* https://pytorch.org/tutorials/advanced/cpp_export.html
* https://pytorch.org/tutorials/advanced/cpp_frontend.html

Application:

* https://github.com/utilForever/RosettaStone

