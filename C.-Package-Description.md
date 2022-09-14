This library is intended to be used for the exploration, sampling of data, training and maintenance of surrogate models. The user is meant to create their own project, and use the different available methods for such purpose. The library is divided into three main parts:

- data: Main package for handling everything related to data acquisition and preprocessing.
- train: It provides an algorithm for training a surrogate model and producing all required data for using it with brains-py.
- utils: A set of classes to provide support in useful tasks that are typically required when using the library.

## 1. Data (Acquisition and Preprocessing)

### 1.1 Sampling

The sampling package includes the class Sampler in order to manage the connection to the drivers, the generation of signals to be sent to the device, and the creation of a text file (IO.dat) to store the input-output relationship. The class is constantly writing on the same text file (IO.dat), to avoid having all data in memory. The data is divided into the same number of columns as the number of electrodes in the device. For example, in an 8-electrode device with 7 activation electrodes and a single readout electrode, this is specified in the first row of the text file, as follows:

```
# Input 0, Input 1, Input 2, Input 3, Input 4, Input 5, Input 6, Output 0
```

The text file can be loaded into memory as a numpy array, as follows:

```
import numpy as np
data = np.loadtxt("IO.dat")
```

The default YAML configurations (sampling_configs.yaml) to perform this task are as follows:
```
save_directory: tmp/my_save_dir # directory path to save the sampled data
data_name: awesome_device # Please specify a proper name for your sampling measurement.
driver:
  instrument_type: cdaq_to_cdaq # Type of driver that will be loaded
  inverted_output: True # If the amplifier circuitry is inverting amplifier
  instruments_setup: 
        multiple_devices: False  # Whether you want to gather data from single or multiple devices at the same time. The last option is only possible for a PCB with support for multiple devices.
        # If True, device names (e.g., A: ) should be specified
        # If false, device names should be removed.

        activation_sampling_frequency: 5000 # Digital-to-Analogue Converter (DAC) module update rate
        readout_sampling_frequency: 10000 # Analogue-to-Digital Converter (ADC) sampling rate

        #If true, the oversampled points will be averaged
        #If false, the oversampled points will be presented as they are.
        average_io_point_difference: True # Whenever there is a sampling time difference between the DAC and ADC whether if you want to average it or not. For example in this case the DAC is set to 5000 Hz and the ADC to 10000 Hz, leading to a readout that is two points per point that is sent. 
        # Note: For sampling data for a surrogate model, this option MUST be true, regardless of DAC/ADC sampling rates.

        trigger_source: cDAQ2 # Defines what the triggering source to start the reading will be. This can be checked in the NI Max software.
        
        activation_instrument: cDAQ2Mod1 # Module of the chassis that will be used for sending data to the device
        activation_channels: [4, 3, 5, 2, 0, 7, 1] # Analogue channels of DAC from which data will be sent to the device. This depends on how the device was wire bonded to the DAC. If you did not wire-bond the device yourself, check the original schematic that contains this information.
        # The devices might perform in a different way depending on what ranges are you using. Shallower ranges might prevent the exploitation of the whole functionality of the device, while broader ranges might damage the device. There is a sweet spot that needs to be found before gathering the sampling data. There is more information about this on the Jupyter notebooks available in brainspy-tasks, particularly on the execution of IV curves. Once the activation voltage ranges are defined, these will be saved within the surrogate model, to allow software-based linear transformations from any range into their corresponding ranges for the electrodes chosen as data input electrodes. 
        activation_voltage_ranges: 
                [-0.46 ,  0.48], # According to these configurations, ranges corresponding to DAC channel 4
                [-1.35 ,  1 ], # According to these configurations, ranges corresponding to DAC channel 3
                [-1.4   ,  1.2], # According to these configurations, ranges corresponding to DAC channel 5
                [-1.4   ,  1.45], # According to these configurations, ranges corresponding to DAC channel 2
                [-1.4   ,  0.9  ], # According to these configurations, ranges corresponding to DAC channel 0
                [-1.4 ,  1.5], # According to these configurations, ranges corresponding to DAC channel 7
                [-1.2 ,  0.3] # According to these configurations, ranges corresponding to DAC channel 1
                ] 

# Note: Activation voltage ranges SHOULD be fine-tuned for a better surrogate model.
# Please modify them according to a sample batch
# Desired sample batch should NOT contain clipping (positive and negative current values)
# Desired sample batch should have a balanced current distribution

        activation_channel_mask: [1,1,1,1,1,1,1] # Whether you want to omit a certain channel (by setting it to zero). In this case all channels are accepted, if we wanted to remove channel 4, we would do [0,1,1,1,1,1,1].

        readout_instrument: cDAQ2Mod8 # Module of the chassis that will read the output(s) from the device
        readout_channels: [3] # Analogue input channel(s) of ADC, from which the output(s) of the device will be read.

  amplification: [39.17] # Amplification factor of Amplifier;
  # Maximum/Minimum measured current: +158/-158 nA
  # Maximum/Minimum Op Amp. output voltage: +4/-4 V
  # Amplification equation: abs(Maximum measured current)/abs(Maximum Op. Amp output voltage)
  # Amplification: 158/4 = 39.5
  # Note that amplification value should be re-calculated for each setup separately.

setup_insights:
  #does not take effect on measurements, for documenting purposes.
  gain_info: 50MOhm # Feedback resistance of Op. Amp
  schematic: "\t   ao1   ao6   ao0\n
  \t    #     #     #\n
  \tao3 #           # output\n     
  \t    #     #     #\n
  \t   ao5   ao2   ao4\n"
  setup_name: 'quick' # It can be Darwin, Pinky, Brains, Quick or any other name you want
  device_comments: 'Electrode 3 not working properly.' # This is an example of a comment
  device_material: 'Boron doped silicon'


input_data:

  input_distribution: sawtooth # Desired data shape for data sampling. When sawtooth is taken, there is better coverage on points that are closer to the ranges per electrode, when sinewave is taken there is a bit less coverage for those areas, but faster coverage overall.

  activation_electrode_no: 7 # Number of inputs to the device;
  # activation_electrode_no = #control_electrodes + #input_electrodes

  readout_electrode_no: 1 # Number of output(s) specified for the device;
  # Note: Multiple output device requires dedicated PCB and setup configuration.

  input_frequency: [2, 3, 5, 7, 13, 17, 19] # Input frequencies;
  # These need to be prime numbers. They will be square rooted and multiplied by a factor.
  
  phase: [0,  0,  0, 0,  0, 0, 0] # Phase shift in the input signals per activation channel.
  random_phase_shift_each: 1 # After how many sampling batches do you want to shift your phase again, this ensures faster coverage of the whole input space. Leave it as 0 if you do not want any phase changes. 
  
  
  # Amplitude and offset are calculated from the voltage_ranges specified in the driver/instrument_setup configs field.
  # Amplitude: [0.55, 0.95, 0.95, 0.95, 0.95, 0.95, 0.55] # Example
  # Offset: [-0.15,-0.25,-0.25,-0.25,-0.25,-0.25,-0.15] # Example

  ramp_time: 0.4 # After and before sending a batch, the signal starts and ends from/to zero, and goes up again. This enables the device to stabilise. This variable indicates the amount of time used to ramp up/down to/from the sampling batch.

  batch_time: 0.5 #50 # Batch time in seconds. This is used to calculate the batch_size (batch_time * sampling_frequency), 
                # which is, in turn,  used to calculate the total number of samples (total_sample_no * batch_size). 
                # By default 50, with a sampling frequency of 50 Hz. 
                # A standard value to calculate this is: 50*50/activation_frequency
                
  number_batches: 3880 # Default value for a nice coverage: 3880
```



### 1.2 Postprocessing

It reads the IO.dat file and converts it into a NumPy array, saving it together with the original configurations with which the data for training the device was sampled into a compressed NumPy file named postprocessed_data.npz. During this process, it also performs the following:

- Clipping (Optional): The output from the devices typically produces a low-intensity current that is in the order of nano-Amperes (nA). In order to measure such a small current, the device transforms it into a Voltage with an Operational Amplifier. This operational amplifier has some limitations in the output range that it can measure, after which the data is clipped. This clipping is around one value, rather than being a strict value. Depending on the purpose of the research, it might be needed to clip the data from the device. There are two options:
  
  - Applying (strict) clipping during postprocessing: If this is applied, the deep neural network will extrapolate values outside of the clipping value. These values are, in principle accurate, but there is no way to verify them on hardware, as the hardware would be clipped by the operational amplifier.
  - Not apply any clipping during postprocessing: If no clipping is applied, the deep neural network will try to adjust to the values of the clipping. Since these are not always fixed, it might struggle to get accurate responses near the clipping value, although it will perform very well on the rest of the range.
- Extraction of data for consistency checks: During this postprocessing step, a charging signal and a reference signal are extracted from the sampled data. These signals can be used later on to compare how a device is behaving in the present against how it was behaving during the sampling, against the same fraction of input data.
  
- Extraction of relevant electrode information: The postprocessing also extracts information about the electrodes from the configurations with which the data was sampled. This information is needed by brains-py to use it as a surrogate model, and it consists of:
  
  - electrode_no: Total number of electrodes in the device
    
  - activation_electrodes:
    
    - electrode no: Number of activation electrodes used for gathering the data
      
    - voltage_ranges: Voltage ranges are used for gathering the data. It contains the ranges per activation electrode, where the shape is (electrode_no, 2). Being the second dimension of the shape the representation for the minimum and maximum of the ranges, respectively. This allows to access the minimum activation voltage ranges as ranges[:,0] and the maximum activation voltage ranges as [:,1].
      
  
  - output_electrodes:
    - electrode_no : Number of output electrodes used for gathering the data
      - clipping_value: The value is used to apply a clipping to the sampling data within the specified limit values. This value can be used to simulate the clipping that will occur in the real setup.
      - amplification: Amplification correction factor used in the device to correct the amplification applied to the output current in order to convert it into voltage before its readout.
  
  ### 1.3 Dataset
  
  The dataset class is a child of torch.utils.data.Dataset. It simply loads the data from a NumPy file and treats the outputs as if they were current in nA, but divides them with the amplification factor. It also loads the relevant information from the electrodes, to save them into the surrogate model.

  ### 1.4 Usage Example of data acquisition and postprocessing
You can use the sampler by just instantiating the sampler class and calling the sample() method. This method returns to the path where the data was saved, you can reuse it for calling the postprocessing. The example goes as follows:
  ```
import matplotlib
matplotlib.use('Agg') # To allow non-graphical plotting

from brainspy.utils.io import load_configs # To allow loading configs from a yaml file
from bspysmg.data.postprocess import post_process

sampling_configs = load_configs('sampling_configs.yaml')

sampler = Sampler(sampling_configs)
path_to_data = sampler.sample()

inputs, outputs, info_dictionary = post_process(path_to_data, clipping_value=None)
print(f"max out {OUTPUTS.max()} max min {OUTPUTS.min()} shape {OUTPUTS.shape}"
  ```
## 2. Training

It has a default algorithm to train the data considering the conversion into nano-Amperes. It performs a gradient descent-based regression problem with a given neural network structure. The neural network structure can be defined using printing the information in nano-Amperes, as the root mean squared error. Note that the model is trained with the original nA current, and not the converted-to-voltage value that comes out from the operational amplifier. 

It also creates several useful plots to check how the training went and compare the regions with most errors in the model. The default YAML configurations (smg_configs.yaml) for this task are:
```
results_base_dir: tmp/output/conv_model # Path to the directory where output files are saved.

model_structure: # Surrogate model Neural Network model structure;
  hidden_sizes:
    - 90
    - 90
    - 90
    - 90
    - 90
  D_in: 7
  D_out: 1
  batch_norm: False
  activation: relu

hyperparameters: # Neural Network Hyperparameters for training phase;
  epochs: 100 # Number of tries on the total training dataset;
  # Note: The higher the more accurate model on "Training" dataset
  # Note: Should be chosen appropriately to prevent "Overfitting"
  learning_rate: 1.0e-03 # The smaller the learning rate the longer time for the model to be trained

data:
  dataset_paths:
    ["/home/unai/Downloads/model_data/changing_phase/postprocessed_data.npz"]
    # Paths to the sampled data, which should be either gathered in training, validation and testing data or split later with split_percentages
 

  steps: 3 # Number of steps that the dataset will skip
  batch_size: 256 # Batch size used during training
  worker_no: 0 # how many subprocesses to use for data loading. 0 means that the data will be loaded in the main process. (default: 0)
  pin_memory: False # If True, the data loader will copy Tensors into device/CUDA pinned memory before returning them. 

  split_percentages: # Default config. where you have collected separate data for training, validation, and testing data in separate measurements. # Only works if there is a single dataset path
    - 0.8 # Training data
    - 0.1 # Dev/validation data
    - 0.1 # Test data

```

### 2.1 Usage example of training

The training process, can be run as follows:
```
from brainspy.utils.io import load_configs
from bspysmg.model.training import generate_surrogate_model

smg_configs = load_configs('smg_configs.yaml')
generate_surrogate_model(smg_configs)
```

### 2.1 Usage example of the whole pipeline
The whole pipeline for gathering data and training a surrogate model can also be executed all together, as follows:
```
import os
import matplotlib
matplotlib.use('Agg')

from brainspy.utils.io import load_configs
from bspysmg.data.sampling import Sampler
from bspysmg.data.postprocess import post_process
from bspysmg.model.training import generate_surrogate_model

smg_configs = load_configs("smg_configs_template.yaml")
sampler_configs = load_configs('sampling_configs_template.yaml')

sampler = Sampler(sampler_configs)
dataset_path = sampler.sample()
_, outputs, _ = post_process(dataset_path,clipping_value=None)

smg_configs['data']['dataset_paths'] = [os.path.join(dataset_path,'postprocessed_data.npz')]
generate_surrogate_model(smg_configs)  
```

## 3. Utils
### 3.1 IV Curves
The IV curves are used to measure the current to voltage relationship of a single activation electrode against a single output electrode. It sends a sawtooth like signal from zero, to a minimum voltage range, to a maximum voltage range and back to zero. It measures the output with regard to this input. This method can be used for characterising devices. More information about IV curves can be found in the jupyter notebooks of https://github.com/brainedarwin/brainspy-tasks

#### 3.1.1 Simple IV Curves
For making a measurement on a single electrode of a device, the object IVMeasurement can be used. It is the most simple and flexible approach for doing these sorts of measurements. Measurements can be done over hardware devices or surrogate models. You can either measure a single electrode or loop it around in order to perform more than one IV measurement on different electrodes. How the data of the measurements is stored or plotted is left to the users of the library.

Below, you can find an example of the configurations needed to do this on hardware:

```
processor_type: 'cdaq_to_cdaq'
waveform:
  plateau_length: 30
  slope_length: 30

driver:

    amplification: [39.5] # Amplification factor of Amplifier;
    # Maximum/Minimum measured current: +158/-158 nA
    # Maximum/Minimum Op Amp. output voltage: +4/-4 V
    # Amplification equation: abs(Maximum measured current)/abs(Maximum Op. Amp output voltage)
    # Amplification: 158/4 = 39.5
    # Note that amplification value should be re-calculated for each setup seperately.

    inverted_output: True # If the amplifier circuitry is inverting amplifier

    instruments_setup: 
      multiple_devices: False # If True, device names (e.g., A: ) should be specified
      # If false, device names should be removed.

      trigger_source: cDAQ2
      activation_sampling_frequency: 5000 # Digital-to-Analogue Converter module update rate
      readout_sampling_frequency: 10000 # Analogue-to-Digital Converter sampling rate
      average_io_point_difference: True # Averaging mode of the ADC output;
      #If true, the oversampled points will be averaged,
      #If false, the oversampled points will be presented as they are.
      activation_instrument: cDAQ2Mod2
      activation_channels: [6, 0, 7, 5, 2, 4, 3] # Analogue output channels of DAC
      activation_voltage_ranges:
        [
          [-0.8, 0.8],
          [-0.8, 0.8],
          [-0.8, 0.8],
          [-0.8, 0.8],
          [-0.8, 0.8],
          [-0.8, 0.8],
          [-0.8, 0.8],
        ]
      activation_channel_mask: [1, 1, 1, 1, 1, 1, 1]
      readout_instrument: cDAQ2Mod8
      readout_channels: [0] # Analogue input channel(s) of ADC
```

With the corresponding code for doing a single measurement. 

```
import matplotlib.pyplot as plt
from brainspy.utils.io import load_configs
from bspysmg.utils.iv.simple import IVMeasurement

configs = load_configs('configs_simple.yaml')
measurement = IVMeasurement(configs)

electrode_idx = 0
inputs, outputs = measurement.iv_curve(
            measurement.driver.get_voltage_ranges()[electrode_idx, 0].item(), # Take the minimum of the ranges of all the activation electrodes
            measurement.driver.get_voltage_ranges()[electrode_idx, 1].item(), # Take the maximum of the ranges of all the activation electrodes
            point_no=1000, # Number of points that will be used to produce the sawtooth signal that will be sent.
            input_electrode=electrode_idx, # What electrode number will be measured. This can be used within a for loop to measure all of them
            show_plot=True, # Whether to show the plots or not
            close=True) # Whether to close the drivers after doing a measurement. If you are doing a for loop over this method, you should set it to False, and then either close it manually by calling measurement.close_driver() after preforming the for loop or make sure that the last time you call the method close=False.

plt.figure()
plt.plot(inputs, label='Inputs (V)') # Simple plot over the inputs that were sent to the device
plt.xlabel('Point number')
plt.ylabel('Voltage (V)')
plt.title('Input voltage sent to the device')

plt.figure()
plt.plot(inputs, outputs) # Simple plot on the IV curve response
plt.xlabel('Voltage (V)')
plt.ylabel('Current (nA)')
plt.title('I\V curve')

plt.show()
```
#### 3.1.2 Multiple IV curves
These IV curves have been created in order to measure the electrodes of more than one devices, in PCBs that are compatible for this purpose. This can speed up the device characterisation process, especially when looking for working devices.

Here is an example on how the YAML configurations for a measuring iv curves on all electrodes of two different devices looks like:
```
results_base_dir: 'temp/test/multpleIV' # directory path to save the results' figures

show_plots: True

devices: ["A","B"] # Name of the devices to be measures;
# if you are measuring a single device, you can specify the name, for example: devices: ["A"]
# if you are measuring multiple devices, you can specify the names, for example: ["A", "B"]

shape: 1000 # Number of data points to be measured for the I/V curves;
# the more the numbers, the longer the measurement time

input_signal: # Type of the signal for measuring I/V curves; 'sawtooth' is recommended.
  input_signal_type: 'sawtooth'
  time_in_seconds: 0.2
  direction: 'up'
driver:
    instrument_type: 'cdaq_to_cdaq'
    amplification: [39.5] # Amplification factor of Amplifier;
    # Maximum/Minimum measured current: +158/-158 nA
    # Maximum/Minimum Op Amp. output voltage: +4/-4 V
    # Amplification equation: abs(Maximum measured current)/abs(Maximum Op. Amp output voltage)
    # Amplification: 158/4 = 39.5
    # Note that amplification value should be re-calculated for each setup seperately.

    inverted_output: True # If the amplifier circuitry is inverting amplifier

    instruments_setup: 
      multiple_devices: True # If True, device names (e.g., A: ) should be specified
      # If false, device names should be removed.

      trigger_source: cDAQ2
      activation_sampling_frequency: 5000 # Digital-to-Analogue Converter module update rate
      readout_sampling_frequency: 10000 # Analogue-to-Digital Converter sampling rate
      average_io_point_difference: True # Averaging mode of the ADC output;
      #If true, the oversampled points will be averaged,
      #If false, the oversampled points will be presented as they are.

      A:
            activation_instrument: cDAQ2Mod2
            activation_channels: [6, 0, 7, 5, 2, 4, 3] # Analogue output channels of DAC
            activation_voltage_ranges:
              [
                [-0.8, 0.8],
                [-0.8, 0.8],
                [-0.8, 0.8],
                [-0.8, 0.8],
                [-0.8, 0.8],
                [-0.8, 0.8],
                [-0.8, 0.8],
              ]
            activation_channel_mask: [1, 1, 1, 1, 1, 1, 1]
            readout_instrument: cDAQ2Mod8
            readout_channels: [0] # Analogue input channel(s) of ADC
      B:
        activation_instrument: cDAQ2Mod1
        activation_channels: [4, 3, 5, 2, 0, 7, 1] # Analogue output channels of DAC
        activation_voltage_ranges:
          [
            [-0.35, 0.15],
            [-1.2, 0.8],
            [-1.2, 1.2],
            [-1.2, 1.2],
            [-1.2, 1.2],
            [-1.2, 0.8],
            [-0.35, 0.2],
          ]
        activation_channel_mask: [1, 1, 1, 1, 1, 1, 1]
        readout_instrument: cDAQ2Mod8
        readout_channels: [3] # Analogue input channel(s) of ADC

      # C:
      #   activation_instrument: cDAQ2Mod3
      #   activation_channels: [14, 7, 13, 8, 10, 11, 12] # Analogue output channels of DAC
      #   activation_voltage_ranges:
      #     [
      #       [-0.1, 0.1],
      #       [-0.5, 0.5],
      #       [-0.5, 0.5],
      #       [-0.5, 0.5],
      #       [-0.5, 0.5],
      #       [-0.5, 0.5],
      #       [-0.5, 0.5],
      #     ]
      #   activation_channel_mask: [1, 1, 1, 1, 1, 1, 1]
      #   readout_instrument: cDAQ2Mod8
      #   readout_channels: [2] # Analogue input channel(s) of ADC

      # D:
      #   activation_instrument: cDAQ2Mod3
      #   activation_channels: [0, 2, 5, 3, 4, 6, 1] # Analogue output channels of DAC
      #   activation_voltage_ranges:
      #     [
      #       [-0.4, 0.4],
      #       [-0.4, 0.4],
      #       [-0.4, 0.4],
      #       [-0.4, 0.4],
      #       [-0.4, 0.4],
      #       [-0.4, 0.4],
      #       [-0.4, 0.4],
      #     ]
      #   activation_channel_mask: [1, 1, 1, 1, 1, 1, 1]
      #   readout_instrument: cDAQ2Mod8
      #   readout_channels: [4] # Analogue input channel(s) of ADC

      # E:
      #   activation_instrument: cDAQ2Mod1
      #   activation_channels: [10, 13, 9, 14, 8, 15, 11] # Analogue output channels of DAC
      #   activation_voltage_ranges:
      #     [[-0.5, 0.5], [-0.5, 0.5], [-0.5, 0.5], [-0.5, 0.5], [-0.5, 0.5], [-0.5, 0.5], [-0.5, 0.5]]
      #   activation_channel_mask: [1, 1, 1, 1, 1, 1, 1]
      #   readout_instrument: cDAQ2Mod8
      #   readout_channels: [1] # Analogue input channel(s) of ADC
```

Then, the execution of the multiple IV curves measurement is as follows:

```
from brainspy.utils.io import load_configs
from bspysmg.utils.plots import multi_iv_plot
from bspysmg.utils.iv.multiple import MultiIVMeasurement

configs = load_configs('configs.yaml')

test = MultiIVMeasurement(configs)
configs, inputs, output = test.run_test()
multi_iv_plot(configs, inputs, output)
```



### 3.2 Consistency
The consistency checks help you gauge how much a device has varied in behaviour, in comparison to how it was behaving before. Whenever data is postprocessed, certain information is left aside for these sorts of tests (i.e., charging signal and the reference batch). The consistency check passes the charging data to the hardware device, in order to leave it in a state as similar as possible as how it was before. The consistency check then passes the reference batch, and compares how the device output is against how it was before. You can do it in several runs, and it will provide you with plots about the mean and standard deviation of all those runs.

In order to execute the consistency check, you can do it as follows:
```
from bspysmg.utils.consistency import consistency_check

consistency_check(
        'path/to/your/data/your_data_2022_06_21_172326', # Path to the folder where the sampling was saved and postprocessed
        repetitions=10, # Number of repetitions you want to perform
        )
```

It also accepts for a surrogate model to be passed to the argument model, and it will also perform the comparison against the trained model. You should simply load the model as a Processor instance, and load the trained weights. Then pass the instance to the model argument of the consistency check.
### 3.3 Inputs and Plots
These libraries contain, respectively, the generation of sawtooth and sinewave inputs for sampling devices, as well as relevant plots that are used through the whole library. 