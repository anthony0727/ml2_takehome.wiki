[[img/torchscript.png]]
1. TorchScript code can be invoked in its own interpreter, which is basically a restricted Python interpreter. This interpreter does not acquire the Global Interpreter Lock, and so many requests can be processed on the same instance simultaneously.
2. This format allows us to save the whole model to disk and load it into another environment, such as in a server written in a language other than Python
3. TorchScript gives us a representation in which we can do compiler optimizations on the code to provide more efficient execution
4. TorchScript allows us to interface with many backend/device runtimes that require a broader view of the program than individual operators.



```c++
struct Net: torch::nn::Module {
public:
  Net()
      : c1(torch::nn::Conv2dOptions(1, 6, /*kernel_size=*/{5, 5}).padding({2, 2})),
        c3(torch::nn::Conv2dOptions(6, 16, /*kernel_size=*/{5, 5})),
        c5(torch::nn::Conv2dOptions(16, 120, /*kernel_size=*/{5, 5})),
        f6(120, 84),
        output(84, 10) {
    register_module("c1", c1);
    register_module("c3", c3);
    register_module("c5", c5);
    register_module("f6", f6);
    register_module("output", output);
  }

  torch::Tensor forward(torch::Tensor x);

  torch::nn::Conv2d c1{nullptr};
  torch::nn::Conv2d c3{nullptr};
  torch::nn::Conv2d c5{nullptr};
  torch::nn::Linear f6{nullptr};
  torch::nn::Linear output{nullptr};
};
```

```c++
torch::Tensor Net::forward(torch::Tensor x)
{
  x = c1->forward(x);                       // 6@28x28
  x = torch::relu(x);
  x = torch::max_pool2d(x, {2, 2}, {2, 2}); // 6@14x14
  x = c3->forward(x);                       // 16@10x10
  x = torch::relu(x);
  x = torch::max_pool2d(x, {2, 2}, {2, 2}); // 16@10x10
  x = c5->forward(x);                       // 120@1x1
  x = torch::relu(x);
  x = x.view({x.size(0), -1});
  x = f6->forward(x);     // 120->84
  x = torch::relu(x);
  x = output->forward(x); // 84->10
  x = torch::log_softmax(x, /*dim=*/1);

  return x;
}
```

Reference

Torchscript:
* https://pytorch.org/tutorials/beginner/Intro_to_TorchScript_tutorial.html
* https://pytorch.org/tutorials/advanced/cpp_export.html
