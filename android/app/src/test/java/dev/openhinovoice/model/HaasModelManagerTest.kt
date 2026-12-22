package dev.openhinovoice.model

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class HaasModelManagerTest {

    @Test
    fun supportedModelsCatalogHasUniqueIdsFilenamesAndValidChecksums() {
        val models = HaasModelManager.SUPPORTED_MODELS
        assertEquals(3, models.size)

        val ids = models.map { it.id }.toSet()
        val filenames = models.map { it.filename }.toSet()
        val urls = models.map { it.url }.toSet()
        assertEquals(models.size, ids.size)
        assertEquals(models.size, filenames.size)
        assertEquals(models.size, urls.size)

        val sha256Regex = Regex("^[0-9a-f]{64}$")
        for (spec in models) {
            assertTrue("invalid sha256 for ${spec.id}", sha256Regex.matches(spec.sha256))
            assertTrue("expectedBytes must be positive for ${spec.id}", spec.expectedBytes > 0L)
            assertTrue("url must use https for ${spec.id}", spec.url.startsWith("https://"))
        }
    }

    @Test
    fun findSpecResolvesKnownModelsAndRejectsUnknown() {
        assertEquals(
            HaasModelManager.V15_TERNARY_SPEC,
            HaasModelManager.findSpec(HaasModelManager.MODEL_ID_V15_TERNARY),
        )
        assertEquals(
            HaasModelManager.V15_Q4_SPEC,
            HaasModelManager.findSpec(HaasModelManager.MODEL_ID_V15_Q4),
        )
        assertEquals(
            HaasModelManager.V10_TERNARY_SPEC,
            HaasModelManager.findSpec(HaasModelManager.MODEL_ID_V10_TERNARY),
        )
        assertNull(HaasModelManager.findSpec(""))
        assertNull(HaasModelManager.findSpec("nonexistent-model"))
    }

    @Test
    fun defaultModelMatchesV15TernaryAndIsRecommended() {
        val def = HaasModelManager.DEFAULT_MODEL_SPEC
        assertNotNull(HaasModelManager.findSpec(HaasModelManager.DEFAULT_MODEL_ID))
        assertEquals(HaasModelManager.MODEL_ID_V15_TERNARY, def.id)
        assertTrue(def.recommended)
    }
}
