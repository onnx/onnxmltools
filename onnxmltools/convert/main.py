# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import warnings
from typing import Any, Union

import packaging.version as pv
import onnx
from skl2onnx.common.data_types import DataType as SklearnDataType

from .common import utils
from .common.data_types import DataType

# (feature_name, data_type) pairs that describe the model's inputs
InitialTypes = list[tuple[str, DataType]]
SklearnInitialTypes = list[tuple[str, Union[DataType, SklearnDataType]]]


def _warn_if_deprecated_version(module: Any, minimum: str) -> None:
    """Warns that the installed *module* is older than the next minimum version."""
    version = getattr(module, "__version__", None)
    if version is not None and pv.Version(version) < pv.Version(minimum):
        warnings.warn(
            f"{module.__name__} {version} is deprecated and will not be supported "
            f"by onnxmltools 1.18.0. Upgrade to {module.__name__}>={minimum}.",
            FutureWarning,
            stacklevel=3,
        )


def convert_coreml(
    model: Any,
    name: str | None = None,
    initial_types: InitialTypes | None = None,
    doc_string: str = "",
    target_opset: int | None = None,
    targeted_onnx: str | None = None,
    custom_conversion_functions: dict[str, Any] | None = None,
    custom_shape_calculators: dict[str, Any] | None = None,
) -> onnx.ModelProto:
    if targeted_onnx is not None:
        warnings.warn(
            "targeted_onnx is deprecated. Use target_opset.", DeprecationWarning
        )
    if not utils.coreml_installed():
        raise RuntimeError(
            "coremltools is not installed. Please install coremltools to use this feature."
        )

    from .coreml.convert import convert

    return convert(
        model,
        name,
        initial_types,
        doc_string,
        target_opset,
        targeted_onnx,
        custom_conversion_functions,
        custom_shape_calculators,
    )


def convert_keras(
    model: Any,
    name: str | None = None,
    initial_types: InitialTypes | None = None,
    doc_string: str = "",
    target_opset: int | None = None,
    targeted_onnx: str | None = None,
    channel_first_inputs: list[str] | None = None,
    custom_conversion_functions: dict[str, Any] | None = None,
    custom_shape_calculators: dict[str, Any] | None = None,
    default_batch_size: int = 1,
) -> onnx.ModelProto:
    """
    .. versionchanged:: 1.9.0
        The conversion is now using *tf2onnx*.
    """
    if targeted_onnx is not None:
        warnings.warn(
            "targeted_onnx is deprecated and unused. Use target_opset.",
            DeprecationWarning,
        )
    import tensorflow as tf

    if pv.Version(tf.__version__) < pv.Version("2.0"):
        # Former converter for tensorflow<2.0.
        from keras2onnx import convert_keras as convert

        return convert(model, name, doc_string, target_opset, channel_first_inputs)
    else:
        # For tensorflow>=2.0, new converter based on tf2onnx.
        import tf2onnx

        if not utils.tf2onnx_installed():
            raise RuntimeError(
                "tf2onnx is not installed. Please install it to use this feature."
            )

        if custom_conversion_functions is not None:
            warnings.warn(
                "custom_conversion_functions is not supported any more. Please set it to None."
            )
        if custom_shape_calculators is not None:
            warnings.warn(
                "custom_shape_calculators is not supported any more. Please set it to None."
            )
        if default_batch_size != 1:
            warnings.warn(
                "default_batch_size is not supported any more. Please set it to 1."
            )
        if default_batch_size != 1:
            warnings.warn(
                "default_batch_size is not supported any more. Please set it to 1."
            )

        if initial_types is not None:
            from onnxmltools.convert.common.data_types import (
                FloatTensorType,
                DoubleTensorType,
                Int64TensorType,
                Int32TensorType,
                StringTensorType,
                BooleanTensorType,
            )

            spec = []
            for name, kind in initial_types:
                if isinstance(kind, FloatTensorType):
                    dtype = tf.float32
                elif isinstance(kind, Int64TensorType):
                    dtype = tf.int64
                elif isinstance(kind, Int32TensorType):
                    dtype = tf.int32
                elif isinstance(kind, DoubleTensorType):
                    dtype = tf.float64
                elif isinstance(kind, StringTensorType):
                    dtype = tf.string
                elif isinstance(kind, BooleanTensorType):
                    dtype = tf.bool
                else:
                    raise TypeError(
                        "Unexpected type %r, cannot infer tensorflow type." % type(kind)
                    )
                spec.append(tf.TensorSpec(tuple(kind.shape), dtype, name=name))
            input_signature = tuple(spec)
        else:
            input_signature = None

        model_proto, external_tensor_storage = tf2onnx.convert.from_keras(
            model,
            input_signature=input_signature,
            opset=target_opset,
            custom_ops=None,
            custom_op_handlers=None,
            custom_rewriter=None,
            inputs_as_nchw=channel_first_inputs,
            extra_opset=None,
            shape_override=None,
            target=None,
            large_model=False,
            output_path=None,
        )
        if external_tensor_storage is not None:
            warnings.warn(
                "The current API does not expose the second result 'external_tensor_storage'. "
                "Use tf2onnx directly to get it."
            )
        model_proto.doc_string = doc_string
        return model_proto


def convert_libsvm(
    model: Any,
    name: str | None = None,
    initial_types: InitialTypes | None = None,
    doc_string: str = "",
    target_opset: int | None = None,
    targeted_onnx: str | None = None,
    custom_conversion_functions: dict[str, Any] | None = None,
    custom_shape_calculators: dict[str, Any] | None = None,
) -> onnx.ModelProto:
    if targeted_onnx is not None:
        warnings.warn(
            "targeted_onnx is deprecated. Use target_opset.", DeprecationWarning
        )
    if not utils.libsvm_installed():
        raise RuntimeError(
            "libsvm is not installed. Please install libsvm to use this feature."
        )

    from .libsvm.convert import convert

    return convert(
        model,
        name,
        initial_types,
        doc_string,
        target_opset,
        targeted_onnx,
        custom_conversion_functions,
        custom_shape_calculators,
    )


def convert_catboost(
    model: Any,
    name: str | None = None,
    initial_types: InitialTypes | None = None,
    doc_string: str = "",
    target_opset: int | None = None,
) -> onnx.ModelProto:
    try:
        from catboost.utils import convert_to_onnx_object
    except ImportError:
        raise RuntimeError(
            "CatBoost is not installed or needs to be updated. "
            "Please install/upgrade CatBoost to use this feature."
        )

    return convert_to_onnx_object(
        model,
        export_parameters={"onnx_doc_string": doc_string, "onnx_graph_name": name},
        initial_types=initial_types,
        target_opset=target_opset,
    )


def convert_lightgbm(
    model: Any,
    name: str | None = None,
    initial_types: InitialTypes | None = None,
    doc_string: str = "",
    target_opset: int | None = None,
    targeted_onnx: str | None = None,
    custom_conversion_functions: dict[str, Any] | None = None,
    custom_shape_calculators: dict[str, Any] | None = None,
    without_onnx_ml: bool = False,
    zipmap: bool = True,
    split: int | None = None,
) -> onnx.ModelProto:
    if targeted_onnx is not None:
        warnings.warn(
            "targeted_onnx is deprecated. Use target_opset.", DeprecationWarning
        )
    if not utils.lightgbm_installed():
        raise RuntimeError(
            "lightgbm is not installed. Please install lightgbm to use this feature."
        )
    import lightgbm

    _warn_if_deprecated_version(lightgbm, "4.0.0")

    from .lightgbm.convert import convert

    return convert(
        model,
        name,
        initial_types,
        doc_string,
        target_opset,
        targeted_onnx,
        custom_conversion_functions,
        custom_shape_calculators,
        without_onnx_ml,
        zipmap=zipmap,
        split=split,
    )


def _to_skl2onnx_type(kind: Any) -> Any:
    """Returns the skl2onnx equivalent of an onnxmltools data type.

    skl2onnx accepts only its own ``DataType`` classes. onnxmltools defines
    classes with the same names and constructor arguments, so an onnxmltools
    type is rebuilt as the skl2onnx class of the same name. Other values,
    including skl2onnx types, are returned unchanged.
    """
    if not isinstance(kind, DataType) or isinstance(kind, SklearnDataType):
        return kind

    from skl2onnx.common import data_types as skl2onnx_types

    from .common import data_types as onnxmltools_types

    # Use the nearest onnxmltools base class so that subclasses map too.
    target = None
    for cls in type(kind).__mro__:
        if getattr(onnxmltools_types, cls.__name__, None) is cls:
            target = getattr(skl2onnx_types, cls.__name__, None)
            if target is not None:
                break
    if target is None or target is skl2onnx_types.DataType:
        raise TypeError(
            f"Cannot convert {kind!r} into a skl2onnx data type; "
            "use the types from skl2onnx.common.data_types."
        )

    if isinstance(kind, onnxmltools_types.SequenceType):
        return target(
            _to_skl2onnx_type(kind.element_type),
            shape=kind.shape,
            doc_string=kind.doc_string,
        )
    if isinstance(kind, onnxmltools_types.DictionaryType):
        return target(
            _to_skl2onnx_type(kind.key_type),
            _to_skl2onnx_type(kind.value_type),
            shape=kind.shape,
            doc_string=kind.doc_string,
        )
    if isinstance(kind, onnxmltools_types.TensorType):
        return target(
            shape=kind.shape,
            doc_string=kind.doc_string,
            denotation=kind.denotation,
            channel_denotations=kind.channel_denotations,
        )
    return target(doc_string=kind.doc_string)


def convert_sklearn(
    model: Any,
    name: str | None = None,
    initial_types: SklearnInitialTypes | None = None,
    doc_string: str = "",
    target_opset: int | dict[str, int] | None = None,
    targeted_onnx: str | None = None,
    custom_conversion_functions: dict[Any, Any] | None = None,
    custom_shape_calculators: dict[Any, Any] | None = None,
) -> onnx.ModelProto:
    if targeted_onnx is not None:
        warnings.warn(
            "targeted_onnx is deprecated. Use target_opset.", DeprecationWarning
        )
    if not utils.sklearn_installed():
        raise RuntimeError(
            "scikit-learn is not installed. Please install scikit-learn to use this feature."
        )

    if not utils.skl2onnx_installed():
        raise RuntimeError(
            "skl2onnx is not installed. Please install skl2onnx to use this feature."
        )

    from skl2onnx.convert import convert_sklearn as convert_skl2onnx

    if initial_types is not None:
        initial_types = [
            (input_name, _to_skl2onnx_type(kind)) for input_name, kind in initial_types
        ]

    return convert_skl2onnx(
        model,
        name,
        initial_types=initial_types,
        doc_string=doc_string,
        target_opset=target_opset,
        custom_conversion_functions=custom_conversion_functions,
        custom_shape_calculators=custom_shape_calculators,
    )


def convert_sparkml(
    model: Any,
    name: str | None = None,
    initial_types: InitialTypes | None = None,
    doc_string: str = "",
    target_opset: int | None = None,
    targeted_onnx: str | None = None,
    custom_conversion_functions: dict[str, Any] | None = None,
    custom_shape_calculators: dict[str, Any] | None = None,
    spark_session: Any = None,
) -> onnx.ModelProto:
    if targeted_onnx is not None:
        warnings.warn(
            "targeted_onnx is deprecated. Use target_opset.", DeprecationWarning
        )
    if not utils.sparkml_installed():
        raise RuntimeError(
            "Spark is not installed. Please install Spark to use this feature."
        )

    from .sparkml.convert import convert

    return convert(
        model,
        name,
        initial_types,
        doc_string,
        target_opset,
        targeted_onnx,
        custom_conversion_functions,
        custom_shape_calculators,
        spark_session,
    )


def convert_xgboost(*args: Any, **kwargs: Any) -> onnx.ModelProto:
    if kwargs.get("targeted_onnx", None) is not None:
        warnings.warn(
            "targeted_onnx is deprecated. Use target_opset.", DeprecationWarning
        )
    if not utils.xgboost_installed():
        raise RuntimeError(
            "xgboost is not installed. Please install xgboost to use this feature."
        )
    import xgboost

    _warn_if_deprecated_version(xgboost, "2.0.0")

    from .xgboost.convert import convert

    return convert(*args, **kwargs)


def convert_h2o(*args: Any, **kwargs: Any) -> onnx.ModelProto:
    if kwargs.get("targeted_onnx", None) is not None:
        warnings.warn(
            "targeted_onnx is deprecated. Use target_opset.", DeprecationWarning
        )
    if not utils.h2o_installed():
        raise RuntimeError(
            "h2o is not installed. Please install h2o to use this feature."
        )

    from .h2o.convert import convert

    return convert(*args, **kwargs)


def _collect_input_nodes(graph: Any, outputs: list[str]) -> tuple[set[Any], set[Any]]:
    nodes_to_keep = set()
    input_nodes = set()
    node_inputs = [graph.get_tensor_by_name(ts_).op for ts_ in outputs]
    while node_inputs:
        nd_ = node_inputs[0]
        del node_inputs[0]
        if nd_.type in ["Placeholder", "PlaceholderV2", "PlaceholderWithDefault"]:
            input_nodes.add(nd_)
        if nd_ in nodes_to_keep:
            continue

        nodes_to_keep.add(nd_)
        node_inputs.extend(in_.op for in_ in nd_.inputs)

    return input_nodes, nodes_to_keep


def _convert_tf_wrapper(
    frozen_graph_def: Any,
    name: str | None = None,
    input_names: list[str] | None = None,
    output_names: list[str] | None = None,
    doc_string: str = "",
    target_opset: int | None = None,
    channel_first_inputs: list[str] | None = None,
    debug_mode: bool = False,
    custom_op_conversions: dict[str, Any] | None = None,
    **kwargs: Any,
) -> onnx.ModelProto:
    """
    convert a tensorflow graph def into a ONNX model proto, just like how keras does.
    :param graph_def: the frozen tensorflow graph
    :param name: the converted onnx model internal name
    :param input_names: the inputs name list of the model
    :param output_names: the output name list of the model
    :param doc_string: doc string
    :param target_opset: the targeted onnx model opset
    :param channel_first_inputs: A list of channel first input (not supported yet)
    :param debug_mode: will enable the log and try to convert as much as possible on conversion
    :param kwargs: additional parameters of function `processs_tf_graph
        <https://github.com/onnx/tensorflow-onnx#creating-custom-op-mappings-from-python>`_
    :return an ONNX ModelProto
    """
    import tensorflow as tf
    import tf2onnx

    if target_opset is None:
        target_opset = onnx.defs.onnx_opset_version()

    if not doc_string:
        doc_string = "converted from {}".format(name)

    tf_graph_def = tf2onnx.tfonnx.tf_optimize(
        input_names, output_names, frozen_graph_def, True
    )
    with tf.Graph().as_default() as tf_graph:
        tf.import_graph_def(tf_graph_def, name="")

        if not input_names:
            if output_names is None:
                raise ValueError("output_names must be provided when input_names is not set")
            input_nodes = list(_collect_input_nodes(tf_graph, output_names)[0])
            input_names = [nd_.outputs[0].name for nd_ in input_nodes]
        g = tf2onnx.tfonnx.process_tf_graph(
            tf_graph,
            continue_on_error=debug_mode,
            opset=target_opset,
            custom_op_handlers=custom_op_conversions,
            inputs_as_nchw=channel_first_inputs,
            output_names=output_names,
            input_names=input_names,
            **kwargs,
        )

        onnx_graph = tf2onnx.optimizer.optimize_graph(g)
        model_proto = onnx_graph.make_model(doc_string)

    return model_proto


def convert_tensorflow(
    frozen_graph_def: Any,
    name: str | None = None,
    input_names: list[str] | None = None,
    output_names: list[str] | None = None,
    doc_string: str = "",
    target_opset: int | None = None,
    channel_first_inputs: list[str] | None = None,
    debug_mode: bool = False,
    custom_op_conversions: dict[str, Any] | None = None,
    **kwargs: Any,
) -> onnx.ModelProto:
    import importlib.util

    if importlib.util.find_spec("tf2onnx") is None:
        raise RuntimeError(
            "tf2onnx is not installed, please install it before calling this function."
        )

    return _convert_tf_wrapper(
        frozen_graph_def,
        name,
        input_names,
        output_names,
        doc_string,
        target_opset,
        channel_first_inputs,
        debug_mode,
        custom_op_conversions,
        **kwargs,
    )
