defmodule EMLXAxon.Qwen3.Native do
  @moduledoc """
  Compiler compatible Qwen3 operations backed by the EMLX native plugin.

  These functions keep eager and compiled execution on the same lazy MLX
  callback. Host synchronization remains the responsibility of higher level
  generation code.
  """

  import Nx.Defn

  alias EMLXAxon.Native.Plugin

  deftransform mlp(hidden, norm, gate_proj, up_proj, down_proj, eps) do
    tensors = [hidden, norm, gate_proj, up_proj, down_proj]
    attrs = [eps]

    if Plugin.traced?(tensors) do
      template = Nx.to_template(hidden)

      fused =
        Plugin.metadata(
          Nx.runtime_call(
            template,
            List.to_tuple(tensors),
            [eps: eps],
            &mlp_callback/2
          ),
          "qwen3",
          "mlp",
          tensors,
          attrs,
          template
        )

      Nx.Defn.Kernel.custom_grad(fused, tensors, fn _gradient ->
        raise ArgumentError, "Qwen3 native plugin operation mlp does not support gradients"
      end)
    else
      mlp_callback(List.to_tuple(tensors), eps: eps)
    end
  end

  deftransform kv_cache_attention(
                 query,
                 key,
                 value,
                 k_cache,
                 v_cache,
                 offset,
                 scale,
                 head_dim,
                 theta
               ) do
    validate_attention_inputs!(query, key, value, k_cache, v_cache)
    {batch, tokens, heads, width} = Nx.shape(query)
    output = Nx.template({batch, tokens, heads * width}, Nx.type(query))

    multi_operation(
      "kv_cache_attention",
      [query, key, value, k_cache, v_cache],
      [offset, scale, head_dim, theta],
      {output, Nx.to_template(k_cache), Nx.to_template(v_cache)}
    )
  end

  @doc false
  deftransform kv_cache_attention_tensor_offset(
                 query,
                 key,
                 value,
                 k_cache,
                 v_cache,
                 offset,
                 scale,
                 head_dim,
                 theta
               ) do
    validate_tensor_offset!(offset, query, k_cache)
    {batch, tokens, heads, width} = Nx.shape(query)
    output = Nx.template({batch, tokens, heads * width}, Nx.type(query))

    multi_operation(
      "kv_cache_attention_tensor_offset",
      [query, key, value, k_cache, v_cache, offset],
      [scale, head_dim, theta],
      {output, Nx.to_template(k_cache), Nx.to_template(v_cache)}
    )
  end

  deftransform attention_residual(hidden, attention, projection) do
    single_operation(
      "attention_residual",
      [hidden, attention, projection],
      [],
      Nx.to_template(hidden)
    )
  end

  deftransform attention_block(
                 hidden,
                 norm,
                 q_proj,
                 k_proj,
                 v_proj,
                 o_proj,
                 q_norm,
                 k_norm,
                 k_cache,
                 v_cache,
                 offset,
                 scale,
                 head_dim,
                 theta,
                 eps
               ) do
    multi_operation(
      "attention_block",
      [
        hidden,
        norm,
        q_proj,
        k_proj,
        v_proj,
        o_proj,
        q_norm,
        k_norm,
        k_cache,
        v_cache
      ],
      [
        offset,
        scale,
        head_dim,
        theta,
        eps
      ],
      {Nx.to_template(hidden), Nx.to_template(k_cache), Nx.to_template(v_cache)}
    )
  end

  deftransform layer_dense(
                 hidden,
                 norm1,
                 q_proj,
                 k_proj,
                 v_proj,
                 o_proj,
                 q_norm,
                 k_norm,
                 k_cache,
                 v_cache,
                 norm2,
                 gate_proj,
                 up_proj,
                 down_proj,
                 offset,
                 scale,
                 head_dim,
                 theta,
                 eps
               ) do
    multi_operation(
      "layer_dense",
      [
        hidden,
        norm1,
        q_proj,
        k_proj,
        v_proj,
        o_proj,
        q_norm,
        k_norm,
        k_cache,
        v_cache,
        norm2,
        gate_proj,
        up_proj,
        down_proj
      ],
      [
        offset,
        scale,
        head_dim,
        theta,
        eps
      ],
      {Nx.to_template(hidden), Nx.to_template(k_cache), Nx.to_template(v_cache)}
    )
  end

  deftransform layer_generalized(
                 hidden,
                 norm1,
                 q_proj,
                 k_proj,
                 v_proj,
                 o_proj,
                 q_norm,
                 k_norm,
                 k_cache,
                 v_cache,
                 norm2,
                 gate_proj,
                 up_proj,
                 down_proj,
                 offset,
                 scale,
                 head_dim,
                 theta,
                 eps
               ) do
    {operands, descriptors} =
      {[hidden, norm1, q_norm, k_norm, k_cache, v_cache, norm2], []}
      |> append_linear(q_proj, false)
      |> append_linear(k_proj, false)
      |> append_linear(v_proj, false)
      |> append_linear(o_proj, false)
      |> append_linear(gate_proj, false)
      |> append_linear(up_proj, false)
      |> append_linear(down_proj, false)

    layer_generalized_flat(
      operands,
      descriptors,
      offset,
      scale,
      head_dim,
      theta,
      eps
    )
  end

  @doc false
  deftransform layer_generalized_flat(
                 operands,
                 descriptors,
                 offset,
                 scale,
                 head_dim,
                 theta,
                 eps
               ) do
    unless is_list(operands) and length(operands) >= 14 and
             Enum.all?(operands, &match?(%Nx.Tensor{}, &1)) do
      raise ArgumentError, "generalized Qwen3 layer operands must be a tensor list"
    end

    [hidden, _norm1, _q_norm, _k_norm, k_cache, v_cache | _weights] = operands
    output_type = generalized_output_type(operands, descriptors)
    output = Nx.template(Nx.shape(hidden), output_type)

    multi_operation(
      "layer_generalized",
      operands,
      [
        1,
        offset,
        scale,
        head_dim,
        theta,
        eps,
        7
        | descriptors
      ],
      {output, Nx.to_template(k_cache), Nx.to_template(v_cache)}
    )
  end

  deftransform final_greedy(hidden, norm, lm_head, eps) do
    {batch, _tokens, _hidden_size} = Nx.shape(hidden)

    single_operation(
      "final_greedy",
      [hidden, norm, lm_head],
      [eps],
      Nx.template({batch}, {:u, 32})
    )
  end

  @doc false
  deftransform forward_greedy_dense(
                 hidden,
                 layers,
                 kv_cache,
                 norm,
                 lm_head,
                 offset,
                 scale,
                 head_dim,
                 theta,
                 eps
               ) do
    {operands, cache_templates, layer_count} =
      flatten_dense_layers(hidden, layers, kv_cache, norm, lm_head)

    {batch, _tokens, _hidden_size} = Nx.shape(hidden)
    token_template = Nx.template({batch}, {:u, 32})
    templates = [token_template | cache_templates]

    outputs =
      flat_multi_operation(
        "forward_greedy_dense",
        operands,
        [
          layer_count,
          offset,
          scale,
          head_dim,
          theta,
          eps
        ],
        templates
      )

    unpack_forward_outputs(outputs, layer_count)
  end

  @doc false
  deftransform forward_greedy_chunk_dense(
                 input_ids,
                 embed_tokens,
                 layers,
                 kv_cache,
                 norm,
                 lm_head,
                 offset,
                 count,
                 scale,
                 head_dim,
                 theta,
                 eps
               ) do
    validate_chunk_input!(input_ids, kv_cache, offset, count)

    {layer_operands, cache_templates, layer_count} =
      flatten_dense_layers([], layers, kv_cache, norm, lm_head)

    operands = [input_ids, embed_tokens | layer_operands]
    templates = [Nx.template({count}, {:u, 32}) | cache_templates]

    # Bound eager MLX graphs without introducing async evaluation while tracing.
    submit_each_step = if Plugin.traced?(operands), do: 0, else: 1

    outputs =
      flat_multi_operation(
        "forward_greedy_chunk_dense",
        operands,
        [
          layer_count,
          offset,
          count,
          scale,
          head_dim,
          theta,
          eps,
          submit_each_step
        ],
        templates
      )

    unpack_forward_outputs(outputs, layer_count)
  end

  @doc false
  def prepare_generalized_chunk(layers, lm_head) when is_list(layers) do
    prepare_generalized_chunk(layers, lm_head, nil, nil)
  end

  @doc false
  def prepare_generalized_chunk(layers, lm_head, embed_tokens, norm) when is_list(layers) do
    {prepared_layers, descriptors, next_operand} =
      Enum.reduce(layers, {[], [], 2}, fn layer, {segments, descriptors, operand_index} ->
        {norm1, norm2, q_norm, k_norm, q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj,
         down_proj} = validate_layer!(layer)

        linears =
          Enum.map(
            [q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj],
            &prepare_linear(&1, false)
          )

        {linear_operands, linear_descriptors, next_operand} =
          prepare_linear_segment(linears, operand_index + 6)

        segment = {[norm1, norm2, q_norm, k_norm], linear_operands}
        {[segment | segments], descriptors ++ linear_descriptors, next_operand}
      end)

    {lm_head_operands, lm_head_descriptor, _next_operand} =
      prepare_linear_segment([prepare_linear(lm_head, true)], next_operand + 1)

    prepared_layers = Enum.reverse(prepared_layers)
    descriptors = descriptors ++ lm_head_descriptor

    packed =
      if packable_generalized_plan?(prepared_layers, lm_head_operands, embed_tokens, norm) do
        pack_generalized_plan(
          prepared_layers,
          lm_head_operands,
          descriptors,
          embed_tokens,
          norm,
          lm_head
        )
      else
        nil
      end

    {:qwen3_generalized_chunk, prepared_layers, lm_head_operands, descriptors, packed}
  end

  defp packable_generalized_plan?(prepared_layers, lm_head_operands, embed_tokens, norm) do
    tensors =
      Enum.flat_map(prepared_layers, fn {fixed, linear} -> fixed ++ linear end) ++
        lm_head_operands ++ Enum.reject([embed_tokens, norm], &is_nil/1)

    tensors != [] and not Plugin.traced?(tensors) and
      Enum.all?(tensors, &match?(%Nx.Tensor{data: %EMLX.Backend{}}, &1))
  end

  @doc false
  deftransform forward_greedy_chunk_generalized(
                 input_ids,
                 embed_tokens,
                 layers,
                 kv_cache,
                 norm,
                 lm_head,
                 offset,
                 count,
                 scale,
                 head_dim,
                 theta,
                 eps
               ) do
    validate_chunk_input!(input_ids, kv_cache, offset, count)

    case maybe_packed_chunk_call(
           input_ids,
           embed_tokens,
           layers,
           kv_cache,
           norm,
           offset,
           count,
           scale,
           head_dim,
           theta,
           eps
         ) do
      {:ok, outputs, layer_count} ->
        unpack_forward_outputs(outputs, layer_count)

      :trace ->
        {operands, descriptors, cache_templates, layer_count} =
          flatten_generalized_chunk(layers, kv_cache, input_ids, embed_tokens, norm, lm_head)

        templates = [Nx.template({count}, {:u, 32}) | cache_templates]

        outputs =
          flat_multi_operation(
            "forward_greedy_chunk_generalized",
            operands,
            [
              1,
              layer_count,
              offset,
              count,
              scale,
              head_dim,
              theta,
              eps,
              layer_count * 7 + 1
              | descriptors
            ],
            templates
          )

        unpack_forward_outputs(outputs, layer_count)
    end
  end

  @doc false
  deftransform forward_generalized(
                 hidden,
                 layers,
                 kv_cache,
                 norm,
                 lm_head,
                 offset,
                 scale,
                 head_dim,
                 theta,
                 eps
               ) do
    case maybe_packed_forward_call(
           "forward_generalized",
           hidden,
           layers,
           kv_cache,
           norm,
           lm_head,
           offset,
           scale,
           head_dim,
           theta,
           eps,
           :logits
         ) do
      {:ok, outputs, layer_count} ->
        unpack_forward_outputs(outputs, layer_count)

      :trace ->
        {operands, descriptors, cache_templates, layer_count, logits_template} =
          flatten_generalized_forward(layers, kv_cache, hidden, norm, lm_head)

        templates = [logits_template | cache_templates]

        outputs =
          flat_multi_operation(
            "forward_generalized",
            operands,
            [
              1,
              layer_count,
              offset,
              scale,
              head_dim,
              theta,
              eps,
              layer_count * 7 + 1
              | descriptors
            ],
            templates
          )

        unpack_forward_outputs(outputs, layer_count)
    end
  end

  @doc false
  deftransform forward_greedy_generalized(
                 hidden,
                 layers,
                 kv_cache,
                 norm,
                 lm_head,
                 offset,
                 scale,
                 head_dim,
                 theta,
                 eps
               ) do
    case maybe_packed_forward_call(
           "forward_greedy_generalized",
           hidden,
           layers,
           kv_cache,
           norm,
           lm_head,
           offset,
           scale,
           head_dim,
           theta,
           eps,
           :token
         ) do
      {:ok, outputs, layer_count} ->
        unpack_forward_outputs(outputs, layer_count)

      :trace ->
        {operands, descriptors, cache_templates, layer_count, _logits_template} =
          flatten_generalized_forward(layers, kv_cache, hidden, norm, lm_head)

        {batch, _tokens, _hidden} = Nx.shape(hidden)
        templates = [Nx.template({batch}, {:u, 32}) | cache_templates]

        outputs =
          flat_multi_operation(
            "forward_greedy_generalized",
            operands,
            [
              1,
              layer_count,
              offset,
              scale,
              head_dim,
              theta,
              eps,
              layer_count * 7 + 1
              | descriptors
            ],
            templates
          )

        unpack_forward_outputs(outputs, layer_count)
    end
  end

  @doc false
  def mlp_callback({hidden, norm, gate_proj, up_proj, down_proj}, opts) do
    [output] =
      Plugin.call(
        "qwen3",
        "mlp",
        [hidden, norm, gate_proj, up_proj, down_proj],
        [opts[:eps]],
        Nx.to_template(hidden)
      )

    output
  end

  defp single_operation(callback, tensors, attrs, template) do
    if Plugin.traced?(tensors) do
      fused =
        Plugin.metadata(
          Nx.runtime_call(
            template,
            List.to_tuple(tensors),
            [callback: callback, attrs: attrs, templates: [template], composite: :single],
            &operation_callback/2
          ),
          "qwen3",
          callback,
          tensors,
          attrs,
          template
        )

      unsupported_gradient(fused, tensors, callback)
    else
      operation_callback(tensors,
        callback: callback,
        attrs: attrs,
        templates: [template],
        composite: :single
      )
    end
  end

  defp multi_operation(callback, tensors, attrs, templates) do
    flat_templates = Tuple.to_list(templates)

    if Plugin.traced?(tensors) do
      fused =
        Plugin.metadata(
          Nx.runtime_call(
            templates,
            List.to_tuple(tensors),
            [
              callback: callback,
              attrs: attrs,
              templates: flat_templates,
              composite: :tuple
            ],
            &operation_callback/2
          ),
          "qwen3",
          callback,
          tensors,
          attrs,
          templates
        )

      unsupported_gradient(fused, tensors, callback)
    else
      operation_callback(tensors,
        callback: callback,
        attrs: attrs,
        templates: flat_templates,
        composite: :tuple
      )
    end
  end

  defp flat_multi_operation(callback, tensors, attrs, templates) do
    if Plugin.traced?(tensors) do
      multi_operation(callback, tensors, attrs, List.to_tuple(templates))
      |> Tuple.to_list()
    else
      operation_callback(tensors,
        callback: callback,
        attrs: attrs,
        templates: templates,
        composite: :list
      )
    end
  end

  @doc false
  def operation_callback(operands, opts) when is_tuple(operands) do
    operation_callback(Tuple.to_list(operands), opts)
  end

  def operation_callback(operands, opts) when is_list(operands) do
    outputs =
      Plugin.call(
        "qwen3",
        opts[:callback],
        operands,
        opts[:attrs],
        opts[:templates]
      )

    case opts[:composite] do
      :single -> hd(outputs)
      :tuple -> List.to_tuple(outputs)
      :list -> outputs
    end
  end

  defp unsupported_gradient(value, tensors, callback) do
    Nx.Defn.Kernel.custom_grad(value, tensors, fn _gradient ->
      raise ArgumentError,
            "Qwen3 native plugin operation #{callback} does not support gradients"
    end)
  end

  defp append_linear({operands, descriptors}, tensor, transpose) do
    append_prepared_linear({operands, descriptors}, prepare_linear(tensor, transpose))
  end

  defp prepare_linear(tensor, transpose) do
    {physical, group_size, bits, mode, quantized?} = physical_linear(tensor)
    {physical, group_size, bits, mode, quantized?, transpose}
  end

  defp append_prepared_linear(
         {operands, descriptors},
         {physical, group_size, bits, mode, quantized?, transpose}
       ) do
    weight_index = length(operands)
    [weight | optional] = physical
    operands = operands ++ [weight]

    {operands, scales_index, biases_index} =
      case optional do
        [] ->
          {operands, -1, -1}

        [scales] ->
          {operands ++ [scales], weight_index + 1, -1}

        [scales, biases] ->
          {operands ++ [scales, biases], weight_index + 1, weight_index + 2}
      end

    kind = if quantized?, do: 1, else: 0

    descriptor = [
      kind,
      weight_index,
      scales_index,
      biases_index,
      group_size,
      bits,
      quantization_mode(mode),
      if(quantized? or transpose, do: 1, else: 0)
    ]

    {operands, descriptors ++ descriptor}
  end

  defp flatten_generalized_chunk(
         {:qwen3_generalized_chunk, prepared_layers, lm_head_operands, descriptors},
         kv_cache,
         input_ids,
         embed_tokens,
         norm,
         lm_head
       ) do
    flatten_generalized_chunk(
      {:qwen3_generalized_chunk, prepared_layers, lm_head_operands, descriptors, nil},
      kv_cache,
      input_ids,
      embed_tokens,
      norm,
      lm_head
    )
  end

  defp flatten_generalized_chunk(
         {:qwen3_generalized_chunk, prepared_layers, lm_head_operands, descriptors, _packed},
         kv_cache,
         input_ids,
         embed_tokens,
         norm,
         _lm_head
       ) do
    unless length(prepared_layers) == length(kv_cache) and prepared_layers != [] do
      raise ArgumentError,
            "Qwen3 layers and KV cache must have the same nonzero length, got " <>
              "#{length(prepared_layers)} prepared layers and #{length(kv_cache)} caches"
    end

    {layer_segments, cache_templates} =
      Enum.zip_with(prepared_layers, kv_cache, fn {fixed, linear_operands}, cache ->
        {k_cache, v_cache} = cache_tensors!(cache)

        {[fixed, [k_cache, v_cache], linear_operands],
         [Nx.to_template(k_cache), Nx.to_template(v_cache)]}
      end)
      |> Enum.unzip()

    operands = List.flatten([[input_ids, embed_tokens], layer_segments, [norm], lm_head_operands])
    {operands, descriptors, List.flatten(cache_templates), length(prepared_layers)}
  end

  defp flatten_generalized_chunk(
         layers,
         kv_cache,
         input_ids,
         embed_tokens,
         norm,
         lm_head
       ) do
    {operands, descriptors, cache_templates, layer_count} =
      flatten_generalized_layers(
        layers,
        kv_cache,
        [input_ids, embed_tokens],
        [],
        []
      )

    {operands, descriptors} = append_linear({operands ++ [norm], descriptors}, lm_head, true)
    {operands, descriptors, cache_templates, layer_count}
  end

  defp flatten_generalized_forward(
         {:qwen3_generalized_chunk, prepared_layers, lm_head_operands, descriptors, packed},
         kv_cache,
         hidden,
         norm,
         lm_head
       ) do
    unless length(prepared_layers) == length(kv_cache) and prepared_layers != [] do
      raise ArgumentError,
            "Qwen3 layers and KV cache must have the same nonzero length, got " <>
              "#{length(prepared_layers)} prepared layers and #{length(kv_cache)} caches"
    end

    {layer_segments, cache_templates} =
      Enum.zip_with(prepared_layers, kv_cache, fn {fixed, linear_operands}, cache ->
        {k_cache, v_cache} = cache_tensors!(cache)

        {[fixed, [k_cache, v_cache], linear_operands],
         [Nx.to_template(k_cache), Nx.to_template(v_cache)]}
      end)
      |> Enum.unzip()

    operands = List.flatten([[hidden], layer_segments, [norm], lm_head_operands])
    {batch, _tokens, _hidden} = Nx.shape(hidden)

    forward_descriptors =
      case packed do
        %{forward_descriptors: descs} -> descs
        _other -> shift_linear_descriptors(descriptors, -1)
      end

    logits_template =
      case packed do
        %{vocab_size: vocab, logits_type: type} ->
          Nx.template({batch, vocab}, type)

        _other ->
          vocab = linear_out_features(lm_head)
          Nx.template({batch, vocab}, logits_output_type(hidden, lm_head))
      end

    {operands, forward_descriptors, List.flatten(cache_templates), length(prepared_layers),
     logits_template}
  end

  defp flatten_generalized_forward(layers, kv_cache, hidden, norm, lm_head)
       when is_list(layers) do
    plan = prepare_generalized_chunk(layers, lm_head, nil, norm)
    flatten_generalized_forward(plan, kv_cache, hidden, norm, lm_head)
  end

  defp prepare_linear_segment(linears, operand_index) do
    Enum.reduce(linears, {[], [], operand_index}, fn
      {physical, group_size, bits, mode, quantized?, transpose}, {operands, descriptors, index} ->
        physical_count = length(physical)
        scales_index = if physical_count >= 2, do: index + 1, else: -1
        biases_index = if physical_count == 3, do: index + 2, else: -1

        descriptor = [
          if(quantized?, do: 1, else: 0),
          index,
          scales_index,
          biases_index,
          group_size,
          bits,
          quantization_mode(mode),
          if(quantized? or transpose, do: 1, else: 0)
        ]

        {operands ++ physical, descriptors ++ descriptor, index + physical_count}
    end)
  end

  defp pack_generalized_plan(
         prepared_layers,
         lm_head_operands,
         descriptors,
         embed_tokens,
         norm,
         lm_head
       ) do
    layer_packs =
      Enum.map(prepared_layers, fn {fixed, linear_operands} ->
        %{
          fixed_refs: Enum.map(fixed, &tensor_ref!/1),
          linear_refs: Enum.map(linear_operands, &tensor_ref!/1)
        }
      end)

    device =
      case layer_packs do
        [%{fixed_refs: [{device, _} | _]} | _] -> device
        _other -> raise ArgumentError, "Qwen3 generalized plan has no layer tensors"
      end

    %{
      device: device,
      layer_packs: layer_packs,
      lm_head_refs: Enum.map(lm_head_operands, &tensor_ref!/1),
      # Chunk layout starts at operand 2 (input_ids, embed); forward at 1 (hidden).
      descriptors: descriptors,
      forward_descriptors: shift_linear_descriptors(descriptors, -1),
      embed_ref: if(embed_tokens, do: tensor_ref!(embed_tokens)),
      norm_ref: if(norm, do: tensor_ref!(norm)),
      vocab_size: linear_out_features(lm_head),
      # Match MLX quantized_matmul promotion from the activation dtype (norm/embed)
      # plus lm_head scales/biases — not the packed uint weight dtype.
      logits_type:
        logits_output_type(
          norm || embed_tokens || List.first(lm_head_operands) || lm_head,
          lm_head
        )
    }
  end

  defp shift_linear_descriptors(descriptors, delta) do
    descriptors
    |> Enum.chunk_every(8)
    |> Enum.flat_map(fn
      [kind, weight_index, scales_index, biases_index, group_size, bits, mode, transpose] ->
        [
          kind,
          weight_index + delta,
          shift_operand_index(scales_index, delta),
          shift_operand_index(biases_index, delta),
          group_size,
          bits,
          mode,
          transpose
        ]

      _other ->
        raise ArgumentError, "invalid generalized Qwen3 linear descriptor width"
    end)
  end

  defp shift_operand_index(-1, _delta), do: -1
  defp shift_operand_index(index, delta) when is_integer(index), do: index + delta

  defp maybe_packed_chunk_call(
         input_ids,
         embed_tokens,
         {:qwen3_generalized_chunk, _layers, _lm, _desc, %{device: device} = packed},
         kv_cache,
         norm,
         offset,
         count,
         scale,
         head_dim,
         theta,
         eps
       ) do
    probe = [input_ids, embed_tokens, norm | Enum.flat_map(kv_cache, &Tuple.to_list/1)]

    if Plugin.traced?(probe) do
      :trace
    else
      {refs, cache_templates, layer_count} =
        assemble_chunk_refs(packed, input_ids, embed_tokens, kv_cache, norm)

      encoded_attrs =
        Plugin.encode_attrs([
          1,
          layer_count,
          offset,
          count,
          scale,
          head_dim,
          theta,
          eps,
          layer_count * 7 + 1
          | packed.descriptors
        ])

      templates = [Nx.template({count}, {:u, 32}) | cache_templates]

      outputs =
        Plugin.call_refs(
          "qwen3",
          "forward_greedy_chunk_generalized",
          device,
          refs,
          encoded_attrs,
          templates
        )

      {:ok, outputs, layer_count}
    end
  end

  defp maybe_packed_chunk_call(_, _, _, _, _, _, _, _, _, _, _), do: :trace

  defp maybe_packed_forward_call(
         callback,
         hidden,
         {:qwen3_generalized_chunk, _layers, _lm, _desc, %{device: device} = packed},
         kv_cache,
         norm,
         _lm_head,
         offset,
         scale,
         head_dim,
         theta,
         eps,
         primary
       ) do
    probe = [hidden, norm | Enum.flat_map(kv_cache, &Tuple.to_list/1)]

    if Plugin.traced?(probe) do
      :trace
    else
      {refs, cache_templates, layer_count} = assemble_forward_refs(packed, hidden, kv_cache, norm)
      {batch, _tokens, _hidden} = Nx.shape(hidden)

      primary_template =
        case primary do
          :token ->
            Nx.template({batch}, {:u, 32})

          :logits ->
            Nx.template({batch, packed.vocab_size}, packed.logits_type)
        end

      encoded_attrs =
        Plugin.encode_attrs([
          1,
          layer_count,
          offset,
          scale,
          head_dim,
          theta,
          eps,
          layer_count * 7 + 1
          | packed.forward_descriptors
        ])

      templates = [primary_template | cache_templates]

      outputs =
        Plugin.call_refs(
          "qwen3",
          callback,
          device,
          refs,
          encoded_attrs,
          templates
        )

      {:ok, outputs, layer_count}
    end
  end

  defp maybe_packed_forward_call(_, _, _, _, _, _, _, _, _, _, _, _), do: :trace

  defp assemble_chunk_refs(packed, input_ids, embed_tokens, kv_cache, norm) do
    embed_ref = packed.embed_ref || tensor_ref!(embed_tokens)
    norm_ref = packed.norm_ref || tensor_ref!(norm)
    {input_device, input_ref} = tensor_ref!(input_ids)

    unless input_device == packed.device do
      raise ArgumentError, "plugin operands must use one EMLX device"
    end

    {layer_refs, cache_templates} =
      Enum.zip_with(packed.layer_packs, kv_cache, fn layer_pack, cache ->
        {k_cache, v_cache} = cache_tensors!(cache)
        {k_device, k_ref} = tensor_ref!(k_cache)
        {v_device, v_ref} = tensor_ref!(v_cache)

        unless k_device == packed.device and v_device == packed.device do
          raise ArgumentError, "plugin operands must use one EMLX device"
        end

        refs =
          Enum.map(layer_pack.fixed_refs, &elem(&1, 1)) ++
            [k_ref, v_ref] ++ Enum.map(layer_pack.linear_refs, &elem(&1, 1))

        {refs, [Nx.to_template(k_cache), Nx.to_template(v_cache)]}
      end)
      |> Enum.unzip()

    refs =
      [input_ref, elem(embed_ref, 1)] ++
        List.flatten(layer_refs) ++
        [elem(norm_ref, 1) | Enum.map(packed.lm_head_refs, &elem(&1, 1))]

    {refs, List.flatten(cache_templates), length(packed.layer_packs)}
  end

  defp assemble_forward_refs(packed, hidden, kv_cache, norm) do
    norm_ref = packed.norm_ref || tensor_ref!(norm)
    {hidden_device, hidden_ref} = tensor_ref!(hidden)

    unless hidden_device == packed.device do
      raise ArgumentError, "plugin operands must use one EMLX device"
    end

    {layer_refs, cache_templates} =
      Enum.zip_with(packed.layer_packs, kv_cache, fn layer_pack, cache ->
        {k_cache, v_cache} = cache_tensors!(cache)
        {k_device, k_ref} = tensor_ref!(k_cache)
        {v_device, v_ref} = tensor_ref!(v_cache)

        unless k_device == packed.device and v_device == packed.device do
          raise ArgumentError, "plugin operands must use one EMLX device"
        end

        refs =
          Enum.map(layer_pack.fixed_refs, &elem(&1, 1)) ++
            [k_ref, v_ref] ++ Enum.map(layer_pack.linear_refs, &elem(&1, 1))

        {refs, [Nx.to_template(k_cache), Nx.to_template(v_cache)]}
      end)
      |> Enum.unzip()

    refs =
      [hidden_ref] ++
        List.flatten(layer_refs) ++
        [elem(norm_ref, 1) | Enum.map(packed.lm_head_refs, &elem(&1, 1))]

    {refs, List.flatten(cache_templates), length(packed.layer_packs)}
  end

  defp tensor_ref!(%Nx.Tensor{data: %EMLX.Backend{ref: {device, ref}}})
       when is_atom(device) and is_reference(ref),
       do: {device, ref}

  defp tensor_ref!(other) do
    case EMLX.Backend.from_nx(other) do
      {device, ref} when is_atom(device) and is_reference(ref) -> {device, ref}
    end
  end

  defp linear_out_features(%Nx.Tensor{
         data: %EMLX.Backend{
           quantization_config: %EMLX.Quantization.Config{scales: scales}
         }
       }),
       do: elem(Nx.shape(scales), 0)

  defp linear_out_features(%Nx.Tensor{} = tensor), do: elem(Nx.shape(tensor), 0)

  # MLX quantized_matmul in the plugin returns float32 even when scales are bf16;
  # the Elixir Nx.dot quantized path may keep bf16. Advertise the plugin dtype.
  defp logits_output_type(_hidden_or_weight, %Nx.Tensor{
         data: %EMLX.Backend{quantization_config: %EMLX.Quantization.Config{}}
       }),
       do: {:f, 32}

  defp logits_output_type(_hidden_or_weight, %Nx.Tensor{
         data: %Nx.Defn.Expr{op: :metadata, args: [_inner, %{__EMLX_QUANT__: %{}}]}
       }),
       do: {:f, 32}

  defp logits_output_type(hidden_or_weight, %Nx.Tensor{} = lm_head) do
    mlx_merge_type(Nx.type(hidden_or_weight), Nx.type(lm_head))
  end

  defp flatten_dense_layers(first, layers, kv_cache, norm, lm_head) do
    {reversed_operands, reversed_templates, layer_count} =
      do_flatten_dense_layers(layers, kv_cache, [], [], 0)

    if layer_count == 0 do
      raise ArgumentError, "Qwen3 layers and KV cache must not be empty"
    end

    operands =
      case first do
        [] -> :lists.reverse(reversed_operands) ++ [norm, lm_head]
        tensor -> [tensor | :lists.reverse(reversed_operands)] ++ [norm, lm_head]
      end

    {operands, :lists.reverse(reversed_templates), layer_count}
  end

  defp do_flatten_dense_layers([], [], operands, templates, layer_count),
    do: {operands, templates, layer_count}

  defp do_flatten_dense_layers(
         [layer | layers],
         [cache | caches],
         operands,
         templates,
         layer_count
       ) do
    {norm1, norm2, q_norm, k_norm, q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj} =
      validate_layer!(layer)

    {k_cache, v_cache} = cache_tensors!(cache)

    fields = [
      norm1,
      norm2,
      q_norm,
      k_norm,
      q_proj,
      k_proj,
      v_proj,
      o_proj,
      gate_proj,
      up_proj,
      down_proj,
      k_cache,
      v_cache
    ]

    do_flatten_dense_layers(
      layers,
      caches,
      Enum.reverse(fields, operands),
      [Nx.to_template(v_cache), Nx.to_template(k_cache) | templates],
      layer_count + 1
    )
  end

  defp do_flatten_dense_layers(layers, caches, _operands, _templates, _layer_count) do
    raise ArgumentError,
          "Qwen3 layers and KV cache must have the same nonzero length, got " <>
            "#{length(layers)} remaining layers and #{length(caches)} remaining caches"
  end

  defp flatten_generalized_layers([], [], operands, descriptors, cache_templates) do
    layer_count = div(length(cache_templates), 2)

    if layer_count == 0 do
      raise ArgumentError, "Qwen3 layers and KV cache must not be empty"
    end

    {operands, descriptors, cache_templates, layer_count}
  end

  defp flatten_generalized_layers(
         [layer | layers],
         [cache | caches],
         operands,
         descriptors,
         cache_templates
       ) do
    {norm1, norm2, q_norm, k_norm, q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj} =
      validate_layer!(layer)

    {k_cache, v_cache} = cache_tensors!(cache)

    {operands, descriptors} =
      {operands ++ [norm1, norm2, q_norm, k_norm, k_cache, v_cache], descriptors}
      |> append_linear(q_proj, false)
      |> append_linear(k_proj, false)
      |> append_linear(v_proj, false)
      |> append_linear(o_proj, false)
      |> append_linear(gate_proj, false)
      |> append_linear(up_proj, false)
      |> append_linear(down_proj, false)

    flatten_generalized_layers(
      layers,
      caches,
      operands,
      descriptors,
      cache_templates ++ [Nx.to_template(k_cache), Nx.to_template(v_cache)]
    )
  end

  defp flatten_generalized_layers(layers, caches, _operands, _descriptors, _templates) do
    raise ArgumentError,
          "Qwen3 layers and KV cache must have the same nonzero length, got " <>
            "#{length(layers)} remaining layers and #{length(caches)} remaining caches"
  end

  defp validate_layer!(layer) when is_tuple(layer) and tuple_size(layer) == 11, do: layer

  defp validate_layer!(layer) do
    raise ArgumentError,
          "expected a Qwen3 layer tuple with 11 tensors, got: #{inspect(layer)}"
  end

  defp cache_tensors!({%Nx.Tensor{} = k_cache, %Nx.Tensor{} = v_cache}),
    do: {k_cache, v_cache}

  defp cache_tensors!({{device, k_ref}, {device, v_ref}})
       when is_atom(device) and is_reference(k_ref) and is_reference(v_ref) do
    {EMLX.Backend.to_nx({device, k_ref}), EMLX.Backend.to_nx({device, v_ref})}
  end

  defp cache_tensors!(cache) do
    raise ArgumentError,
          "expected a Qwen3 KV cache pair on one EMLX device, got: #{inspect(cache)}"
  end

  defp unpack_forward_outputs([token | cache_outputs], layer_count)
       when length(cache_outputs) == layer_count * 2 do
    {token, cache_outputs |> unpack_cache_outputs([]) |> List.to_tuple()}
  end

  defp unpack_forward_outputs(outputs, layer_count) do
    raise ArgumentError,
          "Qwen3 plugin returned #{length(outputs)} outputs, expected #{1 + layer_count * 2}"
  end

  defp unpack_cache_outputs([k_cache, v_cache | outputs], caches),
    do: unpack_cache_outputs(outputs, [{k_cache, v_cache} | caches])

  defp unpack_cache_outputs([], caches), do: :lists.reverse(caches)

  defp validate_chunk_input!(input_ids, kv_cache, offset, count) do
    unless Nx.shape(input_ids) == {1, 1} do
      raise ArgumentError,
            "Qwen3 chunk input_ids must have shape {1, 1}, got: #{inspect(Nx.shape(input_ids))}"
    end

    unless is_integer(offset) and offset >= 0 do
      raise ArgumentError, "Qwen3 chunk offset must be a nonnegative integer"
    end

    unless is_integer(count) and count > 0 do
      raise ArgumentError, "Qwen3 chunk count must be a positive integer"
    end

    case kv_cache do
      [cache | _] ->
        {k_cache, _v_cache} = cache_tensors!(cache)
        capacity = elem(Nx.shape(k_cache), 2)

        if offset > capacity - count do
          raise ArgumentError,
                "Qwen3 chunk requires cache length #{offset + count}, capacity is #{capacity}"
        end

      [] ->
        raise ArgumentError, "Qwen3 layers and KV cache must not be empty"
    end
  end

  defp physical_linear(%Nx.Tensor{
         data: %EMLX.Backend{
           ref: ref,
           quantization_config: %EMLX.Quantization.Config{} = config
         }
       }) do
    physical_weight = EMLX.Backend.to_nx(ref)
    tensors = [physical_weight, config.scales] ++ List.wrap(config.biases)
    {tensors, config.group_size, config.bits, config.mode, true}
  end

  defp physical_linear(%Nx.Tensor{
         data: %Nx.Defn.Expr{
           op: :metadata,
           args: [
             _inner,
             %{
               __EMLX_QUANT__: %{
                 weight: weight,
                 scales: scales,
                 biases: biases,
                 group_size: group_size,
                 bits: bits,
                 mode: mode
               }
             }
           ]
         }
       }) do
    {[weight, scales] ++ List.wrap(biases), group_size, bits, mode, true}
  end

  defp physical_linear(%Nx.Tensor{} = tensor), do: {[tensor], 0, 0, "affine", false}

  defp quantization_mode("affine"), do: 0
  defp quantization_mode("mxfp4"), do: 1
  defp quantization_mode("mxfp8"), do: 2
  defp quantization_mode("nvfp4"), do: 3

  defp quantization_mode(mode) do
    raise ArgumentError, "unsupported Qwen3 quantization mode: #{inspect(mode)}"
  end

  # MLX affine quantized matmul promotes the activation with its scale and bias
  # dtypes. Track those promotions across the fused layer so the static plugin
  # output template matches the lazy MLX result.
  defp generalized_output_type(operands, descriptors) do
    base_type =
      operands
      |> Enum.take(7)
      |> Enum.map(&Nx.type/1)
      |> Enum.reduce(&mlx_merge_type/2)

    descriptors
    |> Enum.chunk_every(8)
    |> Enum.reduce(base_type, fn descriptor, type ->
      case descriptor do
        [0, weight_index, -1, -1, _group_size, _bits, _mode, _transpose] ->
          mlx_merge_type(type, operands |> Enum.fetch!(weight_index) |> Nx.type())

        [1, _weight_index, scales_index, biases_index, _group_size, _bits, 0, _transpose] ->
          type
          |> mlx_merge_type(operands |> Enum.fetch!(scales_index) |> Nx.type())
          |> maybe_merge_bias_type(operands, biases_index)

        [1, _weight_index, _scales_index, _biases_index, _group_size, _bits, mode, _transpose]
        when mode in 1..3 ->
          type

        _other ->
          raise ArgumentError, "invalid generalized Qwen3 linear descriptor"
      end
    end)
  end

  defp maybe_merge_bias_type(type, _operands, -1), do: type

  defp maybe_merge_bias_type(type, operands, index) do
    mlx_merge_type(type, operands |> Enum.fetch!(index) |> Nx.type())
  end

  # MLX follows JAX promotion here, while Nx currently promotes this pair to
  # f16. The native callback must advertise the dtype MLX will actually return.
  defp mlx_merge_type({:bf, 16}, {:f, 16}), do: {:f, 32}
  defp mlx_merge_type({:f, 16}, {:bf, 16}), do: {:f, 32}
  defp mlx_merge_type(left, right), do: Nx.Type.merge(left, right)

  defp validate_tensor_offset!(offset, token_tensor, k_cache) do
    unless Nx.shape(offset) in [{}, {1}] and Nx.type(offset) in [{:s, 32}, {:s, 64}] do
      raise ArgumentError, "offset must be a scalar int32 or int64 tensor"
    end

    token_count = elem(Nx.shape(token_tensor), 1)
    capacity = elem(Nx.shape(k_cache), 2)

    unless token_count >= 1 and token_count <= capacity and capacity <= 2_147_483_647 do
      raise ArgumentError,
            "expected 1 <= token_count <= cache_capacity <= INT32_MAX"
    end
  end

  defp validate_attention_inputs!(query, key, value, k_cache, v_cache) do
    Enum.each(
      [query: query, key: key, value: value, k_cache: k_cache, v_cache: v_cache],
      fn {name, tensor} ->
        unless match?(%Nx.Tensor{}, tensor) and tuple_size(Nx.shape(tensor)) == 4 do
          shape = if match?(%Nx.Tensor{}, tensor), do: Nx.shape(tensor), else: :not_a_tensor

          raise ArgumentError,
                "Qwen3 #{name} expects rank 4, got shape: #{inspect(shape)}"
        end
      end
    )
  end
end
