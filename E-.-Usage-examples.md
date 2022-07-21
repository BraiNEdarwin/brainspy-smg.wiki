
## SAMPLER EXAMPLE
  ```
   import matplotlib
    matplotlib.use('Agg')
    from brainspy.utils.io import load_configs
    from bspysmg.data.postprocess import post_process

    CONFIGS = load_configs(
        'configs/sampling/sampling_configs_template_cdaq_to_cdaq.yaml')

    sampler = Sampler(CONFIGS)
    path_to_data = sampler.sample()

    INPUTS, OUTPUTS, INFO_DICT = post_process(path_to_data,
                                              clipping_value=None)
    print(
        f"max out {OUTPUTS.max()} max min {OUTPUTS.min()} shape {OUTPUTS.shape}"
    )
    plt.show()
```

## EXAMPLE SIMPLE IV CURVE

```    from brainspy.utils.io import load_configs
    from brainspy.utils.pytorch import TorchUtils
    import matplotlib.pyplot as plt
    configs = load_configs('configs/utils/brains_ivcurve_template_simple.yaml')

    #configs = load_configs('configs/utils/brains_ivcurve_template.yaml')
    #configs['driver'] = get_node_configs()

    measurement = IVMeasurement(configs)
    fig, axs = plt.subplots(2, 4)
    j = 0
    on = True
    for i in range(7):
        if i > 3 and on:
            j += 1
            on = False
        inputs, outputs = measurement.iv_curve(
            measurement.driver.get_voltage_ranges()[i, 0].item(),
            measurement.driver.get_voltage_ranges()[i, 1].item(),
            point_no=1000,
            input_electrode=i,
            show_plot=True,
            close=False)
        axs[j, i - (j * 4)].plot(inputs,
                                 TorchUtils.to_numpy(outputs),
                                 label='IV Curve for electrode ' + str(i))
        axs[j, i - (j * 4)].set_xlabel('Voltage (V)')
        axs[j, i - (j * 4)].set_ylabel('Current (nA)')

    #plt.savefig(data_dir + "/iv_plot")

    plt.show()
    #measurement.driver.close_tasks()
```
## Example multiple iv curves
```    from brainspy.utils.io import load_configs
    from bspysmg.utils.plots import multi_iv_plot

    configs = load_configs(
        'configs/utils/brains_ivcurve_template.yaml')

    test = MultiIVMeasurement(configs)
    configs, inputs, output = test.run_test()
    multi_iv_plot(configs, inputs, output)
```

## Whole sampling and training pipeline

```import os
import math
import torch

DATA_NAMES = ['training', 'validation', 'test']


def get_random_phases(activation_electrode_no=7, first_zero=True):
    phases = (torch.rand((3, activation_electrode_no)) -
              0.5) * 720  # Get values between -360 and 360 (degrees)
    phases *= (math.pi / 180)  # convert to radians
    if first_zero:  # Enable the training dataset to have zero phase
        phases[0] *= 0
    return phases.detach().cpu().numpy().tolist()

if __name__ == '__main__':
    import matplotlib
    matplotlib.use('Agg')
    from brainspy.utils.io import load_configs
    from bspysmg.data.sampling import Sampler
    from bspysmg.data.postprocess import post_process
    from bspysmg.model.training import generate_surrogate_model

    dataset_paths = []
    data_name_base = 'custom_model'
    number_batches = [3880,388,388]
    phases = get_random_phases()


    smg_configs = load_configs("configs/training/smg_configs_template.yaml")

    for i in range(len(DATA_NAMES)):
        sampler_configs = load_configs(
        'configs/sampling/sampling_configs_template_cdaq_to_cdaq.yaml')
        sampler_configs['data_name'] = data_name_base + DATA_NAMES[i]
        sampler_configs['input_data']['phase'] = phases[i]
        sampler_configs['input_data']['number_batches'] = number_batches[i]

        sampler = Sampler(sampler_configs)
        dataset_paths.append(sampler.sample())

        _, outputs, _ = post_process(dataset_paths[-1],
                                                clipping_value=None)
        dataset_paths[-1] = os.path.join(dataset_paths[-1],'postprocessed_data.npz')
        print(
            f"max out {outputs.max()} max min {outputs.min()} shape {outputs.shape}"
        )
    smg_configs['data']['dataset_paths'] = dataset_paths
    generate_surrogate_model(smg_configs)   ```