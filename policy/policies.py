import torch as th
import torch.nn as nn
from gymnasium import spaces
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor, NatureCNN, create_mlp
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.type_aliases import Schedule
from stable_baselines3.common.torch_layers import MlpExtractor

class FlexibleCNNExtractor(BaseFeaturesExtractor):
    """
    Extractor that encodes a single Box observation with a user-defined CNN.
    """
    def __init__(self, observation_space: spaces.Box, cnn_config: list):
        super().__init__(observation_space, features_dim=1)

        layers = []
        in_channels = observation_space.shape[0]

        for out_channels, kernel, stride in cnn_config:
            layers.append(
                nn.Conv2d(in_channels, out_channels, kernel, stride=stride, padding=1)
            )
            layers.append(nn.ReLU())
            in_channels = out_channels
        
        layers.append(nn.Flatten())
        self.cnn_net = nn.Sequential(*layers)

        with th.no_grad():
            sample_input = th.as_tensor(observation_space.sample()[None]).float()
            n_flatten = self.cnn_net(sample_input).shape[1]
            
        self._features_dim = n_flatten

    def forward(self, observations: th.Tensor) -> th.Tensor:
        return self.cnn_net(observations)


class PrivilegedMlpExtractor(MlpExtractor):
    """
    Slices the input features: the actor gets only the front part, the critic gets all of it.
    """
    def __init__(self, feature_dim, net_arch, activation_fn, device, actor_dim):
        super().__init__(feature_dim, net_arch, activation_fn, device)
        self.actor_dim = actor_dim

        policy_arch = net_arch.get("pi", [])

        self.policy_net = nn.Sequential(*create_mlp(self.actor_dim, -1, policy_arch, activation_fn))
        self.latent_dim_pi = policy_arch[-1] if len(policy_arch) > 0 else self.actor_dim

    def forward(self, features: th.Tensor) -> tuple[th.Tensor, th.Tensor]:
        policy_input = features[:, :self.actor_dim]
        value_input = features        
        return self.policy_net(policy_input), self.value_net(value_input)

    def forward_actor(self, features: th.Tensor) -> th.Tensor:
        return self.policy_net(features[:, :self.actor_dim])

    def forward_critic(self, features: th.Tensor) -> th.Tensor:
        return self.value_net(features)


class CustomPrivilegedPolicy(ActorCriticPolicy):
    def __init__(self, observation_space, action_space, lr_schedule, **kwargs):
        super().__init__(observation_space, action_space, lr_schedule, **kwargs)

    def _build_mlp_extractor(self) -> None:
        actor_dim = self.features_extractor.actor_features_dim
        
        self.mlp_extractor = PrivilegedMlpExtractor(
            self.features_dim,
            self.net_arch,
            self.activation_fn,
            self.device,
            actor_dim=actor_dim
        )

class PrivilegedMultimodalExtractor(BaseFeaturesExtractor):
    """
    Extractor that combines actor features with critic-only (privileged) features.
    """
    def __init__(self, observation_space: spaces.Dict, vector_dim: int, privileged_dim: int, cnn_config: list):
        super().__init__(observation_space, features_dim=1)
        
        layers = []
        in_channels = observation_space["feature_map"].shape[0]
        for out_channels, kernel, stride in cnn_config:
            layers.append(nn.Conv2d(in_channels, out_channels, kernel, stride=stride, padding=1))
            layers.append(nn.ReLU())
            in_channels = out_channels
        
        layers.append(nn.Flatten())
        self.cnn_net = nn.Sequential(*layers)
        
        with th.no_grad():
            sample_input = th.as_tensor(observation_space["feature_map"].sample()[None]).float()
            n_flatten = self.cnn_net(sample_input).shape[1]
        
        self.shared_vector_dim = vector_dim
        self.privileged_vector_dim = privileged_dim
        
        self._features_dim = n_flatten + self.shared_vector_dim + self.privileged_vector_dim
        self.actor_features_dim = n_flatten + self.shared_vector_dim

    def forward(self, observations) -> th.Tensor:
        cnn_features = self.cnn_net(observations["feature_map"])
        shared_vector = observations["vector"]
        
        privileged_vector = observations["privileged_vector"]
        
        return th.cat([cnn_features, shared_vector, privileged_vector], dim=1)

class PrivilegedVectorExtractor(BaseFeaturesExtractor):
    """
    Privileged extractor that concatenates a shared `vector` and a `privileged_vector`.
    No feature_map input is used. Actor will see only the `vector` portion (policy cuts accordingly).
    """
    def __init__(self, observation_space: spaces.Dict, vector_dim: int, privileged_dim: int):
        # Total features is vector + privileged
        super().__init__(observation_space, features_dim=vector_dim + privileged_dim)
        self.vector_dim = vector_dim
        self.privileged_dim = privileged_dim
        self._features_dim = vector_dim + privileged_dim
        # Actor should only see the shared vector part
        self.actor_features_dim = vector_dim

    def forward(self, observations) -> th.Tensor:
        shared_vector = observations["vector"]
        privileged_vector = observations["privileged_vector"]
        return th.cat([shared_vector, privileged_vector], dim=1)

class FlexibleMultimodalExtractor(BaseFeaturesExtractor):
    """Generic extractor whose CNN structure is defined by a blueprint (kwargs)."""
    def __init__(self, observation_space: spaces.Dict, vector_dim: int, cnn_config: list):
        
        super().__init__(observation_space, features_dim=1)
        
        layers = []
        in_channels = observation_space["feature_map"].shape[0]
        for out_channels, kernel, stride in cnn_config:
            layers.append(nn.Conv2d(in_channels, out_channels, kernel, stride=stride, padding=1))
            layers.append(nn.ReLU())
            in_channels = out_channels
        
        layers.append(nn.Flatten())
        self.cnn_net = nn.Sequential(*layers)
        
        with th.no_grad():
            sample_input = th.as_tensor(observation_space["feature_map"].sample()[None]).float()
            n_flatten = self.cnn_net(sample_input).shape[1]
            
        self.vector_net = nn.Identity()
        
        self._features_dim = n_flatten + vector_dim

    def forward(self, observations) -> th.Tensor:
        return th.cat([self.cnn_net(observations["feature_map"]), self.vector_net(observations["vector"])], dim=1)

class CustomActorCriticPolicy(ActorCriticPolicy):
    def __init__(self, observation_space, action_space, lr_schedule, **kwargs):
        # features_extractor_class, features_extractor_kwargs, net_arch, activation_fn
        super().__init__(
            observation_space,
            action_space,
            lr_schedule,
            **kwargs
        )

def get_blueprint(name):
    return MODEL_BLUEPRINTS.get(name, MODEL_BLUEPRINTS["naive"])


MODEL_BLUEPRINTS = {
    "naive": {
        "policy_class": CustomActorCriticPolicy,
        "obs_type": "Box",
        "obs_shape": (512,),
        "policy_kwargs": {
            "net_arch": dict(pi=[256, 256], vf=[256, 256]), 
            "activation_fn": nn.ReLU,
        },
        "obs_method": "last_inf"
    },
    "prev_infer_end_cur_emb": {
        "policy_class": CustomActorCriticPolicy,
        "obs_type": "Dict",
        "obs_dict_spec": {"vector": (512,), "feature_map": (128, 31, 31)},
        "policy_kwargs": {
            "features_extractor_class": FlexibleMultimodalExtractor,
            "features_extractor_kwargs": {
                "vector_dim": 512,
                "cnn_config": [(64, 3, 2), (128, 3, 2)]
            },
            "net_arch": dict(pi=[128, 128], vf=[128, 128]),
        },
        "obs_method": "prev_last_inf_cur_emb"
    },
    "cur_emb_stacked_length": {
        "policy_class": CustomActorCriticPolicy,
        "obs_type": "Dict",
        "obs_dict_spec": {"vector": (1,), "feature_map": (128, 31, 31)},
        "policy_kwargs": {
            "features_extractor_class": FlexibleMultimodalExtractor,
            "features_extractor_kwargs": {
                "vector_dim": 1,
                "cnn_config": [(64, 3, 2), (128, 3, 2)]
            },
            "net_arch": dict(pi=[128, 128], vf=[128, 128]),
        },
        "obs_method": "cur_emb_stacked_length"
    },
    
    "raw_input_stacked_length": {
        "policy_class": CustomActorCriticPolicy,
        "obs_type": "Dict",
        "obs_dict_spec": {"vector": (1,), "feature_map": (10, 62, 62)},
        "policy_kwargs": {
            "features_extractor_class": FlexibleMultimodalExtractor,
            "features_extractor_kwargs": {
                "vector_dim": 1,
                "cnn_config": [(64, 3, 2), (128, 3, 2)]
            },
            "net_arch": dict(pi=[256, 256], vf=[256, 256]),
        },
        "obs_method": "raw_input_stacked_length"
    },
    "raw_input_stacked_infer": {
        "policy_class": CustomActorCriticPolicy,
        "obs_type": "Dict",
        "obs_dict_spec": {"vector": (1,), "feature_map": (10, 62, 62)},
        "policy_kwargs": {
            "features_extractor_class": FlexibleMultimodalExtractor,
            "features_extractor_kwargs": {
                "vector_dim": 1,
                "cnn_config": [(64, 3, 2), (128, 3, 2)]
            },
            "net_arch": dict(pi=[256, 256], vf=[256, 256]),
        },
        "obs_method": "raw_input_stacked_length_infer"
    },
    "cur_emb_stacked_length_priv": {
        "policy_class": CustomPrivilegedPolicy, 
        "obs_type": "Dict",
        "obs_dict_spec": {
            "feature_map": (128, 31, 31),
            "vector": (1,),
            "privileged_vector": (6,)
        },
        "policy_kwargs": {
            "features_extractor_class": PrivilegedMultimodalExtractor,
            "features_extractor_kwargs": {
                "vector_dim": 1,
                "privileged_dim": 6,
                "cnn_config": [(64, 3, 2), (128, 3, 2)]
            },
            "net_arch": dict(pi=[256, 256], vf=[256, 256]),
            "activation_fn": nn.LeakyReLU,
        },
        "obs_method": "cur_emb_stacked_length_priv"
    },
    "raw_input_stacked_length_priv": {
        "policy_class": CustomPrivilegedPolicy, 
        "obs_type": "Dict",
        "obs_dict_spec": {
            "feature_map": (10, 62, 62),
            "vector": (1,),
            "privileged_vector": (6,)
        },
        "policy_kwargs": {
            "features_extractor_class": PrivilegedMultimodalExtractor,
            "features_extractor_kwargs": {
                "vector_dim": 1,
                "privileged_dim": 6,
                "cnn_config": [(64, 3, 2), (128, 3, 2)]
            },
            "net_arch": dict(pi=[256, 256], vf=[256, 256]),
            "activation_fn": nn.LeakyReLU,
        },
        "obs_method": "raw_input_stacked_length_priv"
    },
    "raw_input_stacked_length_priv_w_gt": {
        "policy_class": CustomPrivilegedPolicy, 
        "obs_type": "Dict",
        "obs_dict_spec": {
            "feature_map": (10, 62, 62),
            "vector": (1,),
            "privileged_vector": (4,)
        },
        "policy_kwargs": {
            "features_extractor_class": PrivilegedMultimodalExtractor,
            "features_extractor_kwargs": {
                "vector_dim": 1,
                "privileged_dim": 4,
                "cnn_config": [(64, 3, 2), (128, 3, 2)]
            },
            "net_arch": dict(pi=[256, 256], vf=[256, 256]),
            "activation_fn": nn.LeakyReLU,
        },
        "obs_method": "raw_input_stacked_priv_w_gt"
    },
    "raw_input_stacked_length_priv_wo_time": {
        "policy_class": CustomPrivilegedPolicy, 
        "obs_type": "Dict",
        "obs_dict_spec": {
            "feature_map": (10, 62, 62),
            "vector": (1,),
            "privileged_vector": (5,)
        },
        "policy_kwargs": {
            "features_extractor_class": PrivilegedMultimodalExtractor,
            "features_extractor_kwargs": {
                "vector_dim": 1,
                "privileged_dim": 5,
                "cnn_config": [(64, 3, 2), (128, 3, 2)]
            },
            "net_arch": dict(pi=[256, 256], vf=[256, 256]),
            "activation_fn": nn.LeakyReLU,
        },
        "obs_method": "raw_input_stacked_length_priv_wo_time"
    },
    "raw_input_stacked_length_priv_wo_gt": {
        "policy_class": CustomPrivilegedPolicy, 
        "obs_type": "Dict",
        "obs_dict_spec": {
            "feature_map": (10, 62, 62),
            "vector": (1,),
            "privileged_vector": (1,)
        },
        "policy_kwargs": {
            "features_extractor_class": PrivilegedMultimodalExtractor,
            "features_extractor_kwargs": {
                "vector_dim": 1,
                "privileged_dim": 1,
                "cnn_config": [(64, 3, 2), (128, 3, 2)]
            },
            "net_arch": dict(pi=[256, 256], vf=[256, 256]),
            "activation_fn": nn.LeakyReLU,
        },
        "obs_method": "raw_input_stacked_length_priv_wo_gt"
    },
    "raw_input_stacked_length_priv_small_patch": {
        "policy_class": CustomPrivilegedPolicy, 
        "obs_type": "Dict",
        "obs_dict_spec": {
            "feature_map": (10, 31, 31),
            "vector": (1,),
            "privileged_vector": (6,)
        },
        "policy_kwargs": {
            "features_extractor_class": PrivilegedMultimodalExtractor,
            "features_extractor_kwargs": {
                "vector_dim": 1,
                "privileged_dim": 6,
                "cnn_config": [(64, 3, 2), (128, 3, 2)]
            },
            "net_arch": dict(pi=[256, 256], vf=[256, 256]),
            "activation_fn": nn.LeakyReLU,
        },
        "obs_method": "raw_input_stacked_length_priv_small_patch"
    },
}