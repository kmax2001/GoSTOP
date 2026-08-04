import torch.nn.functional as F
import torch.nn.init

from model.common import *
from model.template import Template
#from utils.losses import *
from model.loss import CrossEntropy, L1Truncated, UncertaintyLoss


class FPNEncoder(nn.Module):
    def __init__(self, in_channels=1, out_channels=512, recurrent=False):
        super(FPNEncoder, self).__init__()

        self.conv_bottom_0 = ConvBlock(
            in_channels=in_channels,
            out_channels=32,
            n_convs=2,
            kernel_size=1,
            padding=0,
            downsample=False,
        )
        self.conv_bottom_1 = ConvBlock(
            in_channels=32,
            out_channels=64,
            n_convs=2,
            kernel_size=5,
            padding=0,
            downsample=False,
        )
        self.conv_bottom_2 = ConvBlock(
            in_channels=64,
            out_channels=128,
            n_convs=2,
            kernel_size=5,
            padding=0,
            downsample=False,
        )
        self.conv_bottom_3 = ConvBlock(
            in_channels=128,
            out_channels=256,
            n_convs=2,
            kernel_size=3,
            padding=0,
            downsample=True,
        )
        self.conv_bottom_4 = ConvBlock(
            in_channels=256,
            out_channels=out_channels,
            n_convs=2,
            kernel_size=3,
            padding=0,
            downsample=False,
        )

        self.recurrent = recurrent
        if self.recurrent:
            self.conv_rnn = ConvLSTMCell(out_channels, out_channels, 1)

        self.conv_lateral_3 = nn.Conv2d(
            in_channels=256, out_channels=out_channels, kernel_size=1, bias=True
        )
        self.conv_lateral_2 = nn.Conv2d(
            in_channels=128, out_channels=out_channels, kernel_size=1, bias=True
        )
        self.conv_lateral_1 = nn.Conv2d(
            in_channels=64, out_channels=out_channels, kernel_size=1, bias=True
        )
        self.conv_lateral_0 = nn.Conv2d(
            in_channels=32, out_channels=out_channels, kernel_size=1, bias=True
        )

        self.conv_dealias_3 = nn.Conv2d(
            in_channels=out_channels,
            out_channels=out_channels,
            kernel_size=3,
            padding=1,
            bias=True,
        )
        self.conv_dealias_2 = nn.Conv2d(
            in_channels=out_channels,
            out_channels=out_channels,
            kernel_size=3,
            padding=1,
            bias=True,
        )
        self.conv_dealias_1 = nn.Conv2d(
            in_channels=out_channels,
            out_channels=out_channels,
            kernel_size=3,
            padding=1,
            bias=True,
        )
        self.conv_dealias_0 = nn.Conv2d(
            in_channels=out_channels,
            out_channels=out_channels,
            kernel_size=3,
            padding=1,
            bias=True,
        )
        self.conv_out = nn.Sequential(
            ConvBlock(
                in_channels=out_channels,
                out_channels=out_channels,
                n_convs=1,
                kernel_size=3,
                padding=1,
                downsample=False,
            ),
            nn.Conv2d(
                in_channels=out_channels,
                out_channels=out_channels,
                kernel_size=3,
                padding=1,
                bias=True,
            ),
        )

        self.conv_bottleneck_out = nn.Sequential(
            ConvBlock(
                in_channels=out_channels,
                out_channels=out_channels,
                n_convs=1,
                kernel_size=3,
                padding=1,
                downsample=False,
            ),
            nn.Conv2d(
                in_channels=out_channels,
                out_channels=out_channels,
                kernel_size=3,
                padding=1,
                bias=True,
            ),
        )

    def reset(self):
        if self.recurrent:
            self.conv_rnn.reset()

    def forward(self, x):
        """
        :param x:
        :return: (highest res feature map, lowest res feature map)
        """

        # Bottom-up pathway
        c0 = self.conv_bottom_0(x)  # 31x31
        c1 = self.conv_bottom_1(c0)  # 23x23
        c2 = self.conv_bottom_2(c1)  # 15x15
        c3 = self.conv_bottom_3(c2)  # 5x5
        c4 = self.conv_bottom_4(c3)  # 1x1

        # Top-down pathway (with lateral cnx and de-aliasing)
        p4 = c4
        p3 = self.conv_dealias_3(
            self.conv_lateral_3(c3)
            + F.interpolate(p4, (c3.shape[2], c3.shape[3]), mode="bilinear")
        )
        p2 = self.conv_dealias_2(
            self.conv_lateral_2(c2)
            + F.interpolate(p3, (c2.shape[2], c2.shape[3]), mode="bilinear")
        )
        p1 = self.conv_dealias_1(
            self.conv_lateral_1(c1)
            + F.interpolate(p2, (c1.shape[2], c1.shape[3]), mode="bilinear")
        )
        p0 = self.conv_dealias_0(
            self.conv_lateral_0(c0)
            + F.interpolate(p1, (c0.shape[2], c0.shape[3]), mode="bilinear")
        )

        if self.recurrent:
            p0 = self.conv_rnn(p0)

        return self.conv_out(p0), self.conv_bottleneck_out(c4)


class JointEncoder(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(JointEncoder, self).__init__()

        self.conv1 = ConvBlock(
            in_channels=in_channels, out_channels=64, n_convs=2, downsample=True
        )
        self.conv2 = ConvBlock(
            in_channels=64, out_channels=128, n_convs=2, downsample=True
        )
        self.convlstm0 = ConvLSTMCell(128, 128, 3)
        self.conv3 = ConvBlock(
            in_channels=128, out_channels=256, n_convs=2, downsample=True
        )
        self.conv4 = ConvBlock(
            in_channels=256,
            out_channels=256,
            kernel_size=3,
            padding=0,
            n_convs=1,
            downsample=False,
        )

        # Transformer Addition
        self.flatten = nn.Flatten()
        embed_dim = 256
        num_heads = 8
        self.multihead_attention0 = nn.MultiheadAttention(
            embed_dim, num_heads, batch_first=True
        )

        self.prev_x_res = None
        self.gates = nn.Linear(2 * embed_dim, embed_dim)
        self.ls_layer = LayerScale(embed_dim)

        # Attention Mask Transformer
        self.fusion_layer0 = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.LeakyReLU(0.1),
            nn.Linear(embed_dim, embed_dim),
            nn.LeakyReLU(0.1),
        )
        self.output_layers = nn.Sequential(nn.Linear(embed_dim, 512), nn.LeakyReLU(0.1))
        self.full_batch_size = None

    def reset(self, batch_size = None):
        self.convlstm0.reset(full_batch = batch_size)
        self.prev_x_res = None
        self.full_batch_size = batch_size

    def forward(self, x, attn_mask=None, update= None):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.convlstm0.forward_active(x, update)
        x = self.conv3(x)
        x = self.conv4(x)
        x = self.flatten(x)
        mask = update if update.dtype == torch.bool else (update == 1)  # (B_full,) bool

        if self.prev_x_res is None:
            self.prev_x_res = Variable(torch.zeros((self.full_batch_size,)+x.shape[1:])).to(x.device)

        x = self.fusion_layer0(torch.cat((x, self.prev_x_res[mask]), 1))

        x_attn = x[None, :, :].detach()
        if self.training:
            x_attn = self.multihead_attention0(
                query=x_attn, key=x_attn, value=x_attn, attn_mask=attn_mask.bool()
            )[0].squeeze(0)
        else:
            x_attn = self.multihead_attention0(query=x_attn, key=x_attn, value=x_attn)[
                0
            ].squeeze(0)
        x = x + self.ls_layer(x_attn)

        gate_weight = torch.sigmoid(self.gates(torch.cat((self.prev_x_res[mask], x), 1)))
        
        x = self.prev_x_res[mask] * gate_weight + x * (1 - gate_weight)

        if update is not None:
            self.prev_x_res[mask] = x
            # print(f"Updated prev_x_res with update action.: {update == 1}")
        else:
            self.prev_x_res = x 

        x = self.output_layers(x)

        return x


class LayerScale(nn.Module):
    def __init__(self, dim, init_values=1e-5, inplace=False):
        super().__init__()
        self.inplace = inplace
        self.gamma = nn.Parameter(init_values * torch.ones(dim))

    def forward(self, x):
        gamma = self.gamma
        return x.mul_(gamma) if self.inplace else x * gamma


class TrackerNetC(Template):
    def __init__(
        self,
        representation="time_surfaces_1",
        max_unrolls=16,
        n_vis=8,
        feature_dim=1024,
        patch_size=31,
        init_unrolls=1,
        input_channels=None,
        **kwargs,
    ):
        super(TrackerNetC, self).__init__(
            representation=representation,
            max_unrolls=max_unrolls,
            init_unrolls=init_unrolls,
            n_vis=n_vis,
            patch_size=patch_size,
            **kwargs,
        )
        # Configuration
        self.grayscale_ref = True
        if not isinstance(input_channels, type(None)):
            self.channels_in_per_patch = input_channels

        # Architecture
        self.feature_dim = feature_dim
        self.redir_dim = 128
        self.reference_encoder = FPNEncoder(1, self.feature_dim)
        self.target_encoder = FPNEncoder(self.channels_in_per_patch, self.feature_dim)

        # Correlation3 had k=1, p=0
        self.reference_redir = nn.Conv2d(
            self.feature_dim, self.redir_dim, kernel_size=3, padding=1
        )
        self.target_redir = nn.Conv2d(
            self.feature_dim, self.redir_dim, kernel_size=3, padding=1
        )
        self.softmax = nn.Softmax(dim=2)

        self.joint_encoder = JointEncoder(
            in_channels=1 + 2 * self.redir_dim, out_channels=512
        )
        self.predictor = nn.Linear(in_features=512, out_features=2, bias=False)
        self.flatten = nn.Flatten()

        # Operational
        self.loss = L1Truncated(patch_size=patch_size)
        self.name = f"corr_{self.representation}"

        # Persistent Tensors
        self.f_ref, self.d_ref = None, None

        self.correlation_maps = []
        self.inputs = []
        self.refs = []

    def init_weights(self):
        torch.nn.init.xavier_uniform(self.fc_out.weight)

    def reset(self, batch_size=None):
        self.d_ref, self.f_ref = None, None
        self.joint_encoder.reset(batch_size)
        
    def register_ref(self, x_ref, xx_ref):
        self.f_ref, self.d_ref = self.reference_encoder(
            x_ref
        )   
        # B, feature_dim(384), 62, 62
        self.f_ref = self.reference_redir(self.f_ref)

    def forward(self, x, xx, attn_mask=None, update=None):
        # Feature Extraction
        f0, _ = self.target_encoder(x[:, : self.channels_in_per_patch, :, :])
        mask = update if update.dtype == torch.bool else (update == 1)  # (B_full,) bool

        # Correlation and softmax
        f_corr = (f0 * self.d_ref[mask]).sum(dim=1, keepdim=True)
        f_corr = self.softmax(
            f_corr.view(-1, 1, self.patch_size * self.patch_size)
        ).view(-1, 1, self.patch_size, self.patch_size)

        # Feature re-direction
        f = torch.cat([f_corr, self.target_redir(f0), self.f_ref[mask]], dim=1)
        f = self.joint_encoder(f, attn_mask, update)

        f = self.predictor(f)

        return f, None
