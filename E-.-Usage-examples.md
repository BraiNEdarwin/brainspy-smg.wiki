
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