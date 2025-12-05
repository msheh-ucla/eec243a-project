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

        # ===== LSTM core =====
        self.lstm_decoder = nn.LSTM(
            input_size=neural_dim * self.kernelLen,
            hidden_size=hidden_dim,
            num_layers=layer_dim,
            batch_first=True,
            dropout=self.dropout,
            bidirectional=self.bidirectional,
        )

        self.gru_decoder = self.lstm_decoder # keep name gru to not change code too much
        
        for name, param in self.lstm_decoder.named_parameters():
            if "weight_hh" in name:
                nn.init.orthogonal_(param)
            if "weight_ih" in name:
                nn.init.xavier_uniform_(param)

        for x in range(nDays):
            setattr(self, "inpLayer" + str(x), nn.Linear(neural_dim, neural_dim))

        for x in range(nDays):
            thisLayer = getattr(self, "inpLayer" + str(x))
            thisLayer.weight = torch.nn.Parameter(thisLayer.weight + torch.eye(neural_dim))

        # -------- LSTM --------
        self.hidden_out_dim = hidden_dim * (2 if self.bidirectional else 1)
        self.gru_input_dim = neural_dim * kernelLen
        self.pre_gru_ln = nn.LayerNorm(self.gru_input_dim)
        self.post_gru_stack = nn.Identity()
        # ---------------------------------------

        self.fc_decoder_out = nn.Linear(self.hidden_out_dim, n_classes + 1)

    def forward(self, neuralInput, dayIdx):

        neuralInput = torch.permute(neuralInput, (0, 2, 1)) 
        neuralInput = self.gaussianSmoother(neuralInput)
        neuralInput = torch.permute(neuralInput, (0, 2, 1))  

        dayWeights = torch.index_select(self.dayWeights, 0, dayIdx)
        transformedNeural = torch.einsum("btd,bdk->btk", neuralInput, dayWeights) + torch.index_select(self.dayBias, 0, dayIdx)

        transformedNeural = self.inputLayerNonlinearity(transformedNeural)

        stridedInputs = torch.permute(self.unfolder(torch.unsqueeze(torch.permute(transformedNeural, (0, 2, 1)), 3)),(0, 2, 1),)

        stridedInputs = self.pre_gru_ln(stridedInputs)

        batch_size = transformedNeural.size(0)

        num_directions = 2 if self.bidirectional else 1
        h0 = torch.zeros(
            self.layer_dim * num_directions,
            batch_size,
            self.hidden_dim,
            device=self.device,
        ).requires_grad_()
        c0 = torch.zeros(
            self.layer_dim * num_directions,
            batch_size,
            self.hidden_dim,
            device=self.device,
        ).requires_grad_()

        hid, _ = self.lstm_decoder(stridedInputs, (h0.detach(), c0.detach()))

        hid = self.post_gru_stack(hid)

        seq_out = self.fc_decoder_out(hid)

        return seq_out
