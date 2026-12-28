# Equations, code and checks

Every numbered formula of the handbook. Lines refer to commit `09379dc`.

"Tested" means that `tests/test_handbook_formulas.py` writes the formula again and compares it with the function. "Read" means that the formula was taken from the code by reading and has no numeric test here. "Proposed" has no code.

Prefix every test name with `python -m unittest tests.test_handbook_formulas.`

| Equation | What | file:function | Check | State |
| --- | --- | --- | --- | --- |
| [(1.1)](01-relation-and-example.md) | Register step | [core/data_schema.py:apply_relation](../../src/ergt/core/data_schema.py#L408) | `Decision.test_register_step` | Tested |
| [(2.1)](02-identity-and-field.md) | Identity code and distance | [core/native_solver.py:RawTokenInputAdapter._semantic_ids](../../src/ergt/core/native_solver.py#L86), [core/native_solver.py:RawTokenInputAdapter.forward](../../src/ergt/core/native_solver.py#L109) | `Measurements.test_identity_distance_is_hamming_distance` | Tested |
| [(2.2)](02-identity-and-field.md) | Initial state | [core/physics_core.py:PhysicsNativeSubstrate.forward](../../src/ergt/core/physics_core.py#L518) | None | Read |
| [(2.3)](02-identity-and-field.md) | Message | [core/physics_core.py:PhysicsNativeSubstrate.forward](../../src/ergt/core/physics_core.py#L595) | `Measurements.test_memory_length_cone_admission_action_transport_update` | Tested |
| [(2.4)](02-identity-and-field.md) | Momentum and state update | [core/physics_core.py:PhysicsNativeSubstrate.forward](../../src/ergt/core/physics_core.py#L605) | `Measurements.test_memory_length_cone_admission_action_transport_update` | Tested |
| [(2.5)](02-identity-and-field.md) | Reconstruction deficit | [core/physics_core.py:PhysicsNativeSubstrate._bulk_boundary_deficit](../../src/ergt/core/physics_core.py#L307) | `Measurements.test_memory_length_cone_admission_action_transport_update` | Tested |
| [(3.1)](03-pair-measurements.md) | Coherence, reconstruction | [core/physics_core.py:PhysicsNativeSubstrate._pair_observables](../../src/ergt/core/physics_core.py#L169) | `Measurements.test_pair_measurements_laws_and_gate` | Tested |
| [(3.2)](03-pair-measurements.md) | Identity overlap, locality, bridge | [core/physics_core.py:PhysicsNativeSubstrate._pair_observables](../../src/ergt/core/physics_core.py#L169) | `Measurements.test_pair_measurements_laws_and_gate` | Tested |
| [(3.3)](03-pair-measurements.md) | Stability, density | [core/physics_core.py:PhysicsNativeSubstrate._pair_observables](../../src/ergt/core/physics_core.py#L169) | `Measurements.test_pair_measurements_laws_and_gate` | Tested |
| [(3.4)](03-pair-measurements.md) | Density difference, fit, flow | [core/physics_core.py:PhysicsNativeSubstrate._pair_observables](../../src/ergt/core/physics_core.py#L169) | `Measurements.test_pair_measurements_laws_and_gate` | Tested |
| [(3.5)](03-pair-measurements.md) | Order, novelty | [core/physics_core.py:_normalized_entropy](../../src/ergt/core/physics_core.py#L113), [core/physics_core.py:PhysicsNativeSubstrate._pair_observables](../../src/ergt/core/physics_core.py#L169) | `Measurements.test_pair_measurements_laws_and_gate` | Tested |
| [(3.6)](03-pair-measurements.md) | Boundary reconstructibility | [core/physics_core.py:PhysicsNativeSubstrate._pair_observables](../../src/ergt/core/physics_core.py#L169) | `Measurements.test_pair_measurements_laws_and_gate` | Tested |
| [(4.1)](04-connection-laws.md) | Adhesion | [core/physics_core.py:PhysicsNativeSubstrate._phi_gate](../../src/ergt/core/physics_core.py#L283) | `Measurements.test_pair_measurements_laws_and_gate` | Tested |
| [(4.2)](04-connection-laws.md) | Eight laws | [core/physics_core.py:PhysicsNativeSubstrate._world_potentials](../../src/ergt/core/physics_core.py#L258) | `Measurements.test_pair_measurements_laws_and_gate` | Tested |
| [(5.1)](05-edge-geometry.md) | Edge memory | [core/physics_core.py:PhysicsNativeSubstrate.forward](../../src/ergt/core/physics_core.py#L544) | `Measurements.test_memory_length_cone_admission_action_transport_update` | Tested |
| [(5.2)](05-edge-geometry.md) | Length | [core/physics_core.py:PhysicsNativeSubstrate.forward](../../src/ergt/core/physics_core.py#L659) | `Measurements.test_memory_length_cone_admission_action_transport_update` | Tested |
| [(5.3)](05-edge-geometry.md) | Speed and budget | [core/physics_core.py:PhysicsNativeSubstrate.forward](../../src/ergt/core/physics_core.py#L557) | `Measurements.test_memory_length_cone_admission_action_transport_update` | Tested |
| [(5.4)](05-edge-geometry.md) | Admissible links | [core/physics_core.py:PhysicsNativeSubstrate._sparse_mask](../../src/ergt/core/physics_core.py#L297), [core/physics_core.py:PhysicsNativeSubstrate.forward](../../src/ergt/core/physics_core.py#L551) | `Measurements.test_memory_length_cone_admission_action_transport_update` | Tested |
| [(5.5)](05-edge-geometry.md) | Action | [core/physics_core.py:PhysicsNativeSubstrate.forward](../../src/ergt/core/physics_core.py#L491) | `Measurements.test_memory_length_cone_admission_action_transport_update` | Tested |
| [(5.6)](05-edge-geometry.md) | Transport weights | [core/physics_core.py:PhysicsNativeSubstrate.forward](../../src/ergt/core/physics_core.py#L584) | `Measurements.test_memory_length_cone_admission_action_transport_update` | Tested |
| [(5.7)](05-edge-geometry.md) | Mesh floor | [core/native_solver.py:padding_independent_multiscale_support](../../src/ergt/core/native_solver.py#L257) | `Geometry.test_event_feedback_and_mesh_floor` | Tested |
| [(6.1)](06-events.md) | Relation and presence | [core/physics_core.py:RolePreservingGeometricFieldInducer.forward](../../src/ergt/core/physics_core.py#L870), [core/native_solver.py:_selected_event_fields](../../src/ergt/core/native_solver.py#L983) | None | Read |
| [(6.2)](06-events.md) | Endpoint rule | [core/native_solver.py:IdentityFibreMetricBinder.forward](../../src/ergt/core/native_solver.py#L523), [core/native_solver.py:canonical_identity_fibre_mask](../../src/ergt/core/native_solver.py#L455) | `Geometry.test_endpoints_are_first_mentions_of_the_neighbours` | Tested |
| [(6.3)](06-events.md) | Local cost window | [core/native_solver.py:LocalPhysicalConditionField.forward](../../src/ergt/core/native_solver.py#L700) | None | Read |
| [(6.4)](06-events.md) | Rounding | [core/native_solver.py:registered_hard_action](../../src/ergt/core/native_solver.py#L662), [core/native_solver.py:registered_hard_measurements](../../src/ergt/core/native_solver.py#L622) | `Decision.test_rounding_absorbs_the_geometric_correction` | Tested |
| [(6.5)](06-events.md) | Pair evidence | [core/physics_core.py:RolePreservingGeometricFieldInducer.forward](../../src/ergt/core/physics_core.py#L980) | None | Read |
| [(6.6)](06-events.md) | Feedback on edges | [core/physics_core.py:RolePreservingGeometricFieldInducer.forward](../../src/ergt/core/physics_core.py#L1016) | `Geometry.test_event_feedback_and_mesh_floor` | Tested |
| [(7.1)](07-closure.md) | Least action | [core/product_geodesic.py:product_manifold_geodesic_closure](../../src/ergt/core/product_geodesic.py#L174) | `Geometry.test_closure_is_two_searches_on_token_world_nodes` | Tested |
| [(7.2)](07-closure.md) | Widest path | [core/product_geodesic.py:product_manifold_geodesic_closure](../../src/ergt/core/product_geodesic.py#L174) | `Geometry.test_closure_is_two_searches_on_token_world_nodes` | Tested |
| [(7.3)](07-closure.md) | Bounded correction | [core/native_solver.py:gauge_fixed_world_action](../../src/ergt/core/native_solver.py#L936), [core/native_solver.py:_selected_event_fields](../../src/ergt/core/native_solver.py#L1043) | `Decision.test_rounding_absorbs_the_geometric_correction` | Tested |
| [(7.4)](07-closure.md) | Admission | [a3/a3_decision_rules.py:predicted_graph](../../src/ergt/a3/a3_decision_rules.py#L28) | None | Read |
| [(8.1)](08-decision.md) | State update | [a3/constrained_replica.py:constrained_replica](../../src/ergt/a3/constrained_replica.py#L16) | `Decision.test_hard_decision_keeps_one_path` | Tested |
| [(8.2)](08-decision.md) | Least cost per state | [a3/constrained_replica.py:constrained_replica](../../src/ergt/a3/constrained_replica.py#L16) | `Decision.test_hard_decision_keeps_one_path` | Tested |
| [(8.3)](08-decision.md) | Candidate cost | [a3/constrained_replica.py:constrained_replica](../../src/ergt/a3/constrained_replica.py#L16) | `Decision.test_hard_decision_keeps_one_path` | Tested |
| [(8.4)](08-decision.md) | Answer or abstention | [a3/constrained_replica.py:constrained_replica](../../src/ergt/a3/constrained_replica.py#L16) | `Decision.test_hard_decision_keeps_one_path` | Tested |
| [(8.5)](08-decision.md) | Soft minimum | [core/native_solver.py:_soft_min](../../src/ergt/core/native_solver.py#L618) | `Decision.test_softmin_bounds` | Tested |
| [(8.6)](08-decision.md) | Soft event cost | [core/native_solver.py:soft_min_plus_typed_boundary_solve](../../src/ergt/core/native_solver.py#L1181), [core/native_solver.py:_selected_event_fields](../../src/ergt/core/native_solver.py#L1038) | `Decision.test_soft_solver` | Tested |
| [(8.7)](08-decision.md) | Soft recursion | [core/native_solver.py:soft_min_plus_typed_boundary_solve](../../src/ergt/core/native_solver.py#L1200) | `Decision.test_soft_solver` | Tested |
| [(8.8)](08-decision.md) | Abstention logit | [core/native_solver.py:soft_min_plus_typed_boundary_solve](../../src/ergt/core/native_solver.py#L1225) | `Decision.test_soft_solver` | Tested |
| [(9.1)](09-training.md) | Total loss | [core/native_solver.py:native_geometric_training_loss](../../src/ergt/core/native_solver.py#L1943), [core/physics_core.py:physics_native_training_loss](../../src/ergt/core/physics_core.py#L1230) | `Training.test_total_loss_is_the_written_sum` | Tested |
| [(9.2)](09-training.md) | Teacher weight | [a3/training_support.py:teacher_weight_at](../../src/ergt/a3/training_support.py#L56) | `Training.test_schedules_and_floors` | Tested |
| [(9.3)](09-training.md) | Floors | [a3/training_support.py:apply_boundary_floor](../../src/ergt/a3/training_support.py#L99), [a3/field_supervision_floor.py:apply_field_floor](../../src/ergt/a3/field_supervision_floor.py#L20) | `Training.test_schedules_and_floors` | Tested |
| [(9.4)](09-training.md) | Learning rate | [a3/a3_train.py:lr_multiplier](../../src/ergt/a3/a3_train.py#L45) | `Training.test_schedules_and_floors` | Tested |
| [(10.1)](10-tracing.md) | Rival gap | [a3/constrained_replica.py:constrained_replica](../../src/ergt/a3/constrained_replica.py#L16) | `Decision.test_pivotal_fact` | Tested |
| [(10.2)](10-tracing.md) | Pivotal fact | [a3/reference_solver.py:reference_solve](../../src/ergt/a3/reference_solver.py#L14) | `Decision.test_pivotal_fact` | Tested |
| [(11.1)](11-text-reader.md) | Pointer mass per person | [nt3/model.py:AnchorReader.forward](../../src/ergt/nt3/model.py#L110) | `Composition.test_pair_score_of_the_anchor_reader` | Tested |
| [(11.2)](11-text-reader.md) | Pair score | [nt3/model.py:AnchorReader.forward](../../src/ergt/nt3/model.py#L110) | `Composition.test_pair_score_of_the_anchor_reader` | Tested |
| [(11.3)](11-text-reader.md) | Composition closure | [nt3/kinship.py:solve](../../src/ergt/nt3/kinship.py#L79) | `Composition.test_least_edge_closure` | Tested |
| [(12.1)](12-cost-and-handover.md) | Ledger mean | [experiments/persistent_geometry/modules/field_memory.py:ScopedLedger.estimate](../../experiments/persistent_geometry/modules/field_memory.py#L178) | `Persistence.test_ledger_mean_and_withdrawal` | Tested |
| [(12.2)](12-cost-and-handover.md) | Condition for using a stored rule | None | None | Proposed |
