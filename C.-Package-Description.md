This library is intended to be used as for the exploration, sampling of data, training and maintenance of surrogate models. The user is meant to create their own project, and use the different available methods for such purpose. The library is divided into three main parts:

- data: Main package for handling everything related to data acquisition and preprocessing.
- train: It provides an algorithm for training a surrogate model and producing all required data for using it with brains-py.
- utils: A set of classes to provide support in useful tasks that are typically required when using the library.

## 1. Data (Acquisition and Preprocessing)

### 1.1 Sampling

The sampling package includes the class Sampler in order to manage the connection to the drivers, the generation of signals to be sent to the device, and the creation of a text file (IO.dat) to store the input-output relationship. The class is constantly writing on the same text file (IO.dat), to avoid having all data in memory. The data is divided into the same number of columns as the number of electrodes in the device. For example, in an 8 electrode device with 7 activation electrodes and a single readout electrode, this is specified in the first row of the text file, as follows:

```
# Input 0, Input 1, Input 2, Input 3, Input 4, Input 5, Input 6, Output 0
```

The text file can be loaded into memory as a numpy array, as follows:

```
import numpy as np
data = np.loadtxt("IO.dat")
```

### 1.2 Postprocessing

It reads the IO.dat file and converts it into a NumPy array, saving it together with the original configurations with which the data for training the device was sampled into a compressed NumPy file named postprocessed_data.npz. During this process, it also performs the following:

- Clipping (Optional): The output from the devices typically produces a low-intensity current that is in the order of nano-Amperes (nA). In order to measure such a small current, the device transforms it to a Voltage with an Operational Amplifier. This operational amplifier has some limitations in the output range that it can measure, after which the data is clipped. This clipping is around one value, rather than being a strict value. Depending on the purpose of the research, it might be needed to clip the data from the device. There are two options:
  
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
  

## 2. Training

It has a default algorithm to train the data taking into account the conversion into nano-Amperes. It performs a gradient descent based regression problem with a given neural network structure, printing the information in nano-Amperes, as the root mean squared error. It also creates several useful plots to check how the training went and compare the regions with most error in the model.

## 3. Utils

### 3.1 Consistency

### 3.2 Inputs

### 3.3 Pipeline

### 3.4 Plots