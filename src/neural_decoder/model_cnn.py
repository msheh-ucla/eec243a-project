import torch
from torch import nn

from .augmentations import GaussianSmoothing


class GRUDecoder(nn.Module): # kept same name (GRUDecoder) because easier to switch between files

    def __init__(
        self,
        neural_dim,
        n_classes,
        hidden_dim,
        layer_dim,
        nDays=24,
        dropout=0,
        device="cuda",
        strideLen=4,
        kernelLen=14,
        gaussianSmoothWidth=0,
        bidirectional=False,
    ):
        super(GRUDecoder, self).__init__()

        self.layer_dim = layer_dim
        self.hidden_dim = hidden_dim
        self.neural_dim = neural_dim
        self.n_classes = n_classes
        self.nDays = nDays
        self.device = device
        self.dropout = dropout
        self.strideLen = strideLen
        self.kernelLen = kernelLen
        self.gaussianSmoothWidth = gaussianSmoothWidth
        self.bidirectional = bidirectional

        self.inputLayerNonlinearity = torch.nn.Softsign()

        self.unfolder = torch.nn.Unfold((self.kernelLen, 1), dilation=1, padding=0, stride=self.strideLen)

        self.gaussianSmoother = GaussianSmoothing(neural_dim, 20, self.gaussianSmoothWidth, dim=1)

        self.dayWeights = torch.nn.Parameter(torch.randn(nDays, neural_dim, neural_dim))
        self.dayBias = torch.nn.Parameter(torch.zeros(nDays, 1, neural_dim))

        for x in range(nDays):
            self.dayWeights.data[x, :, :] = torch.eye(neural_dim)

        for x in range(nDays):
            setattr(self, "inpLayer" + str(x), nn.Linear(neural_dim, neural_dim))

        for x in range(nDays):
            thisLayer = getattr(self, "inpLayer" + str(x))
            thisLayer.weight = torch.nn.Parameter(
                thisLayer.weight + torch.eye(neural_dim)
            )

        # -------- CNN core --------

        self.hidden_out_dim = hidden_dim * (2 if bidirectional else 1)
        self.cnn_input_dim = neural_dim * kernelLen
        self.pre_cnn_ln = nn.LayerNorm(self.cnn_input_dim)
        self.input_proj = nn.Linear(self.cnn_input_dim, self.hidden_out_dim)

        # ------------- CNN stack -------------
        cnn_layers = []
        for _ in range(self.layer_dim):
            cnn_layers.append(
                nn.Conv1d(
                    in_channels=self.hidden_out_dim,
                    out_channels=self.hidden_out_dim,
                    kernel_size=3,
                    padding=1
                )
            )
            cnn_layers.append(nn.ReLU())
            if self.dropout > 0:
                cnn_layers.append(nn.Dropout(self.dropout))

        self.cnn_stack = nn.Sequential(*cnn_layers)

        # --------------------------

        self.fc_decoder_out = nn.Linear(self.hidden_out_dim, n_classes + 1)

    def forward(self, neuralInput, dayIdx):

        neuralInput = torch.permute(neuralInput, (0, 2, 1))  
        neuralInput = self.gaussianSmoother(neuralInput)
        neuralInput = torch.permute(neuralInput, (0, 2, 1))  

        dayWeights = torch.index_select(self.dayWeights, 0, dayIdx) 
        transformedNeural = torch.einsum("btd,bdk->btk", neuralInput, dayWeights) + torch.index_select(self.dayBias, 0, dayIdx)  

        transformedNeural = self.inputLayerNonlinearity(transformedNeural)

        stridedInputs = torch.permute(self.unfolder(torch.unsqueeze(torch.permute(transformedNeural, (0, 2, 1)), 3)),(0, 2, 1),)
        
        x = self.pre_cnn_ln(stridedInputs)         
        x = self.input_proj(x)                     
        x = x.transpose(1, 2)                     

        x = self.cnn_stack(x)                       

        x = x.transpose(1, 2)       
        
        seq_out = self.fc_decoder_out(x)           

        return seq_out