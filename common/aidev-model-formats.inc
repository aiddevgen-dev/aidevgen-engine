// aidevgen v1.2.7: the weight formats of each model's experts, read from the headers of the published files
// (a header-only read: the weights are never loaded). one row per model, same ids as aidev-models.inc.
//   experts        the formats of the experts of the 40 layers, most used first
//   guess_experts  the formats of the guessing layer's experts (the same with the helper file: it is a K format too)
// read by common/aidev-plan-tables.cpp (card_cannot_run): a card library that cannot compute one of these formats
// on the card does not get this model; it runs on the processor there. a model without a row is offered on CUDA
// and Vulkan only, as before v1.2.7.
// AIDEV_MODEL_FORMATS(id, experts, guess_experts)
AIDEV_MODEL_FORMATS(mango, "Q4_K,Q5_K,IQ4_XS,Q6_K", "Q5_K")
AIDEV_MODEL_FORMATS(cherry, "Q3_K,Q4_K,IQ3_S,Q5_K", "Q5_K")
AIDEV_MODEL_FORMATS(kiwi, "IQ1_S,IQ2_XXS,IQ1_M,IQ2_XS", "Q4_K")
AIDEV_MODEL_FORMATS(durian, "IQ3_S,IQ4_XS,IQ2_S,IQ2_XXS,IQ2_XS,IQ3_XXS,IQ1_M", "Q4_K")
AIDEV_MODEL_FORMATS(ternberry, "PTQ1_S", "Q4_K")
