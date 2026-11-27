package ma.enset.nn;

import ma.enset.nn.model.InputLayer;
import ma.enset.nn.security.AccessDeniedException;
import ma.enset.nn.security.AuthenticationException;
import ma.enset.nn.security.SecurityContext;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.Test;

import java.nio.file.Files;
import java.nio.file.Path;

import static org.junit.jupiter.api.Assertions.*;

/** Tests des aspects de sécurité et de journalisation. */
class SecurityAspectTest {

    private final SecurityContext ctx = SecurityContext.getInstance();

    @AfterEach
    void logout() {
        ctx.logout();
    }

    @Test
    void anonymeRefuse() {
        ctx.logout();
        assertThrows(AuthenticationException.class, () -> new NeuralNetwork("n").addLayer(new InputLayer("i", 2)));
    }

    @Test
    void mauvaisMotDePasseRefuse() {
        assertThrows(AuthenticationException.class, () -> ctx.login("admin", "faux"));
        assertFalse(ctx.isAuthenticated());
    }

    @Test
    void userSansRoleAdminRefuse() {
        ctx.login("user", "user123");
        assertThrows(AccessDeniedException.class, () -> new NeuralNetwork("n").addLayer(new InputLayer("i", 2)));
    }

    @Test
    void adminAutorise() {
        ctx.login("admin", "admin123");
        NeuralNetwork n = new NeuralNetwork("n");
        assertDoesNotThrow(() -> n.addLayer(new InputLayer("i", 2)));
        assertEquals(1, n.getLayers().size());
    }

    @Test
    void journalisationDesMethodesSansMotDePasse() throws Exception {
        ctx.login("admin", "admin123");
        new NeuralNetwork("journal").addLayer(new InputLayer("i", 2));
        String log = Files.readString(Path.of("logs/application.log"));
        assertTrue(log.contains("--> NeuralNetwork.addLayer"));
        assertTrue(log.contains("[SECURITE] admin autorisé pour NeuralNetwork.addLayer"));
        assertFalse(log.contains("admin123"));
    }
}
